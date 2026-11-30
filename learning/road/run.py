"""One-instance native RRNCO or RADAR inference with independent road replay."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime import load_view, file_hash
from replay import evaluate, InvalidRoute


def inputs(task):
    nodes = task.nodes
    vehicle = json.loads(task.info["vehicle_json"])
    xy = np.column_stack([nodes[k].to_numpy() for k in ("lat", "lon")])
    span = np.ptp(xy, axis=0)
    xy = (xy - xy.min(axis=0)) / np.where(span > 0, span, 1)
    demand = nodes["demand_cm3"].to_numpy()[1:] / vehicle["cargo_capacity_cm3"]
    dist = task.matrices["shortest_distance_m"]
    fields = {"distance_matrix": dist}
    if task.info["problem_type"] == "cvrp":
        fields.update(depot=xy[0], locs=xy[1:], demand=demand)
    else:
        travel = task.matrices["shortest_distance_time_s"]
        scale = float(travel.max()) or 1.0
        start, end = vehicle["operating_window_s"]
        windows = np.column_stack(
            [nodes[k].to_numpy() for k in ("ready_s", "due_s")]
        ).copy()
        windows[0] = (start, end)
        fields.update(
            locs=xy,
            demand_linehaul=demand,
            duration_matrix=travel / scale,
            service_time=nodes["service_s"].to_numpy() / scale,
            time_windows=(windows - start) / scale,
        )
    return {
        k: torch.tensor(v, dtype=torch.float32).unsqueeze(0) for k, v in fields.items()
    }


def update(model, reward, log_likelihood):
    if reward.shape != log_likelihood.shape:
        raise ValueError(
            "expected one trajectory log probability per multi-start reward"
        )
    # A single real instance per process; all starts share its reward baseline.
    advantage = (reward - reward.mean()).detach()
    loss = -(advantage * log_likelihood).mean()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    parameter = next(
        p for p in model.parameters() if p.grad is not None and p.grad.abs().max() > 0
    )
    before = parameter.detach().clone()
    optimizer.step()
    return {
        "loss": loss.item(),
        "gradient_norm": grad.item(),
        "max_parameter_delta": (before - parameter.detach()).abs().max().item(),
    }


def rrnco(args, tensors, n):
    source = args.source / "RRNCO_radar" if args.model == "rrnco-radar" else args.source
    sys.path.insert(0, str(source.resolve()))
    from rrnco.utils import patch_torchrl_specs

    patch_torchrl_specs()
    from rrnco.models import RRNet
    from rrnco.envs.rcvrp import RCVRPEnv
    from rrnco.envs.rmtvrp import RMTVRPEnv
    from tensordict import TensorDict

    env_class = RCVRPEnv if args.view == "cvrp" else RMTVRPEnv
    env = env_class(generator_params={"num_loc": n}, check_solution=False)
    policy = (
        RRNet.load_from_checkpoint(
            str(args.checkpoint),
            map_location="cpu",
            strict=False,
            load_baseline=False,
            weights_only=False,
        )
        .policy.eval()
        .to(args.device)
    )
    trained = torch.load(args.checkpoint, weights_only=False, map_location="cpu")[
        "state_dict"
    ]
    policy.load_state_dict(
        {
            k.removeprefix("policy."): v
            for k, v in trained.items()
            if k.startswith("policy.")
        },
        strict=True,
    )
    state = env.reset(TensorDict(tensors, batch_size=[1])).to(args.device)
    policy.train(args.train_step)
    out = policy(
        state,
        env,
        return_actions=True,
        phase="train" if args.train_step else "val",
        calc_reward=args.train_step,
        num_starts=n + int(args.view == "cvrp"),
    )
    stats = (
        update(policy, out["normalized_reward"], out["log_likelihood"])
        if args.train_step
        else None
    )
    return out["actions"].cpu().tolist(), stats


def matnet(args, tensors, n):
    src = (args.source / "Matnet_radar").resolve()
    sys.path[:0] = [str(src / "acvrp"), str(src)]
    from ACVRPEnv import ACVRPEnv
    from ACVRPModel import ACVRPModel

    with torch.device(args.device):
        model = ACVRPModel(
            embedding_dim=256,
            sqrt_embedding_dim=16,
            encoder_layer_num=5,
            qkv_dim=32,
            sqrt_qkv_dim=32**0.5,
            head_num=8,
            logit_clipping=10,
            ff_hidden_dim=512,
            ms_hidden_dim=16,
            ms_layer1_init=0.5**0.5,
            ms_layer2_init=0.25,
            eval_type="argmax",
            one_hot_seed_cnt=n,
        )
        if args.checkpoint:
            model.load_state_dict(
                torch.load(args.checkpoint, map_location="cpu", weights_only=True)[
                    "model_state_dict"
                ]
            )
        model.train(args.train_step)
        env = ACVRPEnv(node_cnt=n, pomo_size=n)
        env.load_problems_manual(
            (
                tensors["distance_matrix"]
                / tensors["distance_matrix"].amax().clamp_min(1)
            ).to(args.device),
            tensors["demand"].to(args.device),
        )
        model.pre_forward(env.reset()[0])
        state, _, done = env.pre_step()
        log_prob = 0
        while not done:
            action, prob = model(state)
            if args.train_step:
                log_prob = log_prob + prob.clamp_min(1e-30).log()
            state, reward, done = env.step(action)
        stats = update(model, reward, log_prob) if args.train_step else None
        return env.selected_node_list[0].cpu().tolist(), stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", choices=("rrnco", "rrnco-radar", "matnet-radar"), required=True
    )
    p.add_argument("--view", choices=("cvrp", "vrptw"), required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--train-step",
        action="store_true",
        help="one sampled policy gradient step; replay its pre-update trajectories",
    )
    p.add_argument("--random-smoke", action="store_true")
    p.add_argument("--instance", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=20261103)
    a = p.parse_args()
    if a.model == "matnet-radar" and a.view != "cvrp":
        p.error("MatNet ACVRP supports CVRP only")
    if not a.checkpoint and not (a.random_smoke and a.model == "matnet-radar"):
        p.error("a matching checkpoint is required")
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    task = load_view(a.instance, a.view)
    with torch.set_grad_enabled(a.train_step):
        decode = matnet if a.model == "matnet-radar" else rrnco
        candidates, training = decode(a, inputs(task), task.info["customer_count"])
    feasible = 0
    first_invalid = None
    best = None
    for seq in candidates:
        routes, route = [], [0]
        for node in [*seq, 0]:
            if node:
                route.append(node)
            elif len(route) > 1:
                routes.append([*route, 0])
                route = [0]
        try:
            score = evaluate(task, routes)
        except InvalidRoute as exc:
            if first_invalid is None:
                first_invalid = {"routes": routes, "error": str(exc)}
            continue
        feasible += 1
        if best is None or score["distance_m"] < best["distance_m"]:
            best = dict(**score, routes=routes)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(
        json.dumps(
            dict(
                model=a.model,
                instance_id=task.info["instance_id"],
                sha256=file_hash(a.instance),
                view=a.view,
                seed=a.seed,
                candidates=len(candidates),
                feasible=feasible,
                training_step=training,
                checkpoint_sha256=file_hash(a.checkpoint) if a.checkpoint else None,
                weight_source="checkpoint"
                if a.checkpoint
                else "random_interface_smoke",
                **(best or dict(valid=False, **first_invalid)),
            ),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

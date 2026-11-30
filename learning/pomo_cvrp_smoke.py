"""Run the published POMO-CVRP100 policy and score its routes on a portable road instance."""

import argparse
import hashlib
import json
import contextlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch


def scaled_coordinates(nodes):
    lon = nodes["lon"].to_numpy()
    lat = nodes["lat"].to_numpy()
    # Local equirectangular coordinates; one common scale preserves the aspect ratio.
    xy = np.column_stack(((lon - lon[0]) * np.cos(np.deg2rad(lat.mean())), lat - lat[0]))
    xy -= xy.min(axis=0)
    span = xy.max()
    return (xy / span if span > 0 else xy), max(math.radians(span) * 6371008.8, 1.0)


def replay(actions, demand, capacity, distance):
    if len(actions) < 2 or actions[0] != 0 or actions[-1] != 0:
        return None
    if sorted(node for node in actions if node != 0) != list(range(1, len(demand))):
        return None
    routes = []
    start = 0
    for i in range(1, len(actions)):
        if actions[i] == 0:
            if i > start + 1:
                route = actions[start:i + 1]
                if math.fsum(demand[node] for node in route[1:-1]) > capacity:
                    return None
                routes.append(route)
            start = i
    metres = math.fsum(distance[a, b] for route in routes for a, b in zip(route, route[1:]))
    return metres, routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--reader", type=Path, default=Path("sources/EVRPTW-D-HF"))
    parser.add_argument("--pomo", type=Path, default=Path("sources/POMO"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-step", action="store_true", help="exercise one on-policy optimizer update")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from replay import evaluate
    from runtime import file_hash

    src = args.pomo / "NEW_py_ver/CVRP/POMO"
    sys.path[:0] = [str(args.reader.resolve()), str(src.resolve()), str(src.parent.resolve())]
    from instance_file import read_instance
    from CVRPEnv import CVRPEnv
    from CVRPModel import CVRPModel

    task = read_instance(args.instance, "cvrp")
    n = task.info["customer_count"]
    if n != 100:
        parser.error("This smoke uses the 100-customer checkpoint and configuration.")
    capacity = json.loads(task.info["vehicle_json"])["cargo_capacity_cm3"]
    raw_demand = task.nodes["demand_cm3"].to_numpy()
    weight = src / "result/saved_CVRP100_model/checkpoint-30500.pt"
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = CVRPModel(embedding_dim=128, sqrt_embedding_dim=math.sqrt(128),
                      encoder_layer_num=6, qkv_dim=16, head_num=8, logit_clipping=10,
                      ff_hidden_dim=512, eval_type="argmax").to(args.device)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True)["model_state_dict"])
    model.train(args.train_step)
    training = {}

    if args.device == "cuda":
        torch.cuda.synchronize()
    start = time.monotonic()
    with (contextlib.nullcontext() if args.train_step else torch.inference_mode()), torch.device(args.device):
        coordinates, scale_m = scaled_coordinates(task.nodes)
        xy = torch.tensor(coordinates, dtype=torch.float32)[None]
        env = CVRPEnv(problem_size=n, pomo_size=n)
        env.FLAG__use_saved_problems = True
        env.saved_index = 0
        env.saved_depot_xy, env.saved_node_xy = xy[:, :1], xy[:, 1:]
        env.saved_node_demand = torch.tensor(raw_demand[1:] / capacity, dtype=torch.float32)[None]
        env.load_problems(batch_size=1, aug_factor=1)
        initial, _, _ = env.reset()
        model.pre_forward(initial)
        state, _, done = env.pre_step()
        log_probs = []
        while not done:
            action, probability = model(state)
            if args.train_step:
                log_probs.append(probability.log())
            state, _, done = env.step(action)
        seq = env.selected_node_list[0]
        candidates = seq.cpu().tolist()
        if args.train_step:
            roads = torch.tensor(task.matrices["shortest_distance_m"], dtype=torch.float64)
            costs = roads[seq[:, :-1], seq[:, 1:]].sum(dim=1)
            # One instance, one row of rollouts, one common linear distance scale.
            advantage = (costs.mean() - costs) / scale_m
            loss = -(advantage * torch.stack(log_probs).sum(dim=0)).mean()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            if norm.item() == 0:
                raise RuntimeError("zero policy gradient")
            optimizer.step()
            training = {"updates": 1, "loss": loss.item(), "gradient_norm": norm.item(), "reward_scale_m": scale_m}
    decode_seconds = time.monotonic() - start

    feasible = []
    for index, candidate in enumerate(candidates):
        checked = replay(candidate, raw_demand, capacity, task.matrices["shortest_distance_m"])
        if checked is not None:
            verified = evaluate(task, checked[1])
            if not math.isclose(verified["distance_m"], checked[0], rel_tol=1e-10):
                raise ValueError("candidate cost differs from the benchmark replay")
            if args.train_step and not math.isclose(costs[index].item(), checked[0], rel_tol=1e-10):
                raise ValueError("training reward differs from replay")
            feasible.append(checked)
    best = min(feasible, key=lambda result: result[0]) if feasible else None
    total_seconds = time.monotonic() - start
    report = {
        "method": "POMO", "view": "cvrp", "instance_id": task.info["instance_id"],
        "checkpoint": weight.name, "checkpoint_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
        "device": args.device, "torch_version": str(torch.__version__), "seed": 0,
        "sha256": file_hash(args.instance), "training": training,
        "decoding": "sampling" if args.train_step else "greedy",
        "input_and_decode_s": decode_seconds, "input_decode_and_replay_s": total_seconds,
        "candidate_count": len(candidates), "feasible_count": len(feasible),
        "distance_m": best[0] if best else None, "routes": best[1] if best else [],
    }
    if best:
        report["replay"] = evaluate(task, best[1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not best:
        raise SystemExit("No feasible candidate; see output report.")


if __name__ == "__main__":
    main()

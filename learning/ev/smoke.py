"""Chicago EV adapter / single-instance gradient and replay smoke test."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from replay import InvalidRoute, evaluate
from runtime import file_hash, load_view


def as_legacy(task):
    from evrptw_core.schema import EVRPTWInstance

    vehicle = json.loads(task.info["vehicle_json"])
    if vehicle["initial_soc"] != 1:
        raise ValueError("Legacy policies require fully charged departure")
    # Legacy env tracks consumed energy from full against a usable capacity.
    vehicle["battery_capacity_kwh"] *= 1 - vehicle["reserve_soc"]
    rows = task.nodes.to_pylist()
    n = task.info["customer_count"]
    customers = rows[1:n + 1]
    stations = rows[n + 1:]
    if [r["type"] for r in rows] != ["depot"] + ["customer"] * n + ["charging"] * len(stations):
        raise ValueError("Unexpected node order")
    xy = np.array([[r["lon"], r["lat"]] for r in rows])
    xy[:, 0] *= np.cos(np.deg2rad(xy[:, 1].mean()))
    km = task.matrices["shortest_distance_m"] / 1000
    time = task.matrices["shortest_distance_time_s"]
    start, end = vehicle["operating_window_s"]
    return EVRPTWInstance(instance_id=task.info["instance_id"], region_id=task.info["city"],
        mother_board_id="", operating_day_id=task.info["service_date"], day_type=task.info["day_type"],
        working_start_s=start, working_end_s=end, depot=xy[0], customers=xy[1:n+1],
        charging_stations=xy[n+1:], distance_matrix_km=km, shortest_time_matrix_s=time,
        energy_matrix_kwh=km * vehicle["specific_energy_kwh_per_km"], vehicle=vehicle,
        demands_cm3=np.array([r["demand_cm3"] for r in customers]),
        service_time_s=np.array([r["service_s"] for r in customers]),
        tw_s=np.array([[r["ready_s"], r["due_s"]] for r in customers]),
        package_counts=np.zeros(n, dtype=int), cs_time_to_depot_s=time[n+1:, 0],
        raw={"charging_power_kw": [r["charge_kw"] for r in stations]})


def run(args):
    sys.path[:0] = [str(args.legacy.resolve()), str(args.legacy.resolve() / "EVRPTW_Core")]
    from EVRPTW_Benchmark.Reinforcement_Learning.EVRPTW_Env.env import EVRPTWVectorEnv

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    task = load_view(args.instance, "evrptw")
    instance = as_legacy(task)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else {}
    model_args = checkpoint.get("args", {})
    objective = {"mode": "distance", "objective_distance_source": "distance_matrix_km"}
    if args.model == "terran":
        from EVRPTW_Benchmark.Reinforcement_Learning.TERRAN.env_factory import make_terran_env
        from EVRPTW_Benchmark.Reinforcement_Learning.TERRAN.models import Agent
        from EVRPTW_Benchmark.Reinforcement_Learning.TERRAN.rollout import stack_observations
        cfg = checkpoint.get("config", {})
        model_cfg = cfg.get("model", {})
        stable = cfg.get("stable_cost", {})
        mode = model_cfg.get("critic_mode", "legacy")
        if mode == "stable_cost_v1":
            raise ValueError("This TERRAN checkpoint requires economic-cost observations; "
                             "provide a distance-compatible checkpoint for this view")
        policy = Agent(embedding_dim=model_cfg.get("embedding_dim", 256 if checkpoint else 64),
                       n_encode_layers=model_cfg.get("n_encode_layers", 3 if checkpoint else 1),
                       tanh_clipping=model_cfg.get("tanh_clipping", 15.0),
                       use_graph_token=model_cfg.get("use_graph_token", False),
                       use_dynamic_embedding=model_cfg.get("use_dynamic_embedding", False),
                       critic_mode=mode, popart_beta=stable.get("popart_beta", 0.01),
                       popart_min_std=stable.get("popart_min_std", 1.0), device="cpu")
        env = make_terran_env(instance=instance, n_traj=1, use_fast_env=False, training_mode=mode, objective_config=objective)
        if not args.checkpoint:
            obs, _ = env.reset(seed=args.seed)
            action, logp, _, value = policy.get_action_and_value(stack_observations([obs]))
            _, reward, _, _, _ = env.step(action.detach().reshape(-1).tolist())
            target = torch.as_tensor(reward).float().reshape_as(value)
            advantage = target - value
            loss = -(logp.reshape(-1) * advantage.detach().reshape(-1)).mean() + advantage.square().mean()
    else:
        if args.model == "lin":
            from EVRPTW_Benchmark.Reinforcement_Learning.EVRPTW_RL.model import EVRPTWRLPolicy
            from EVRPTW_Benchmark.Reinforcement_Learning.EVRPTW_RL.rollout import rollout
            policy = EVRPTWRLPolicy(embedding_dim=model_args.get("embedding_dim", 128),
                                    structure2vec_rounds=model_args.get("structure2vec_rounds", 3),
                                    graph_aggregation=model_args.get("graph_aggregation", "sum"))
            env = EVRPTWVectorEnv(instance, objective_config=objective)
            kwargs = {}
        else:
            from EVRPTW_Benchmark.Reinforcement_Learning.DRL_TS.model import DRLTSPolicy
            from EVRPTW_Benchmark.Reinforcement_Learning.DRL_TS.rollout import rollout
            from EVRPTW_Benchmark.Reinforcement_Learning.DRL_TS.env import DRLTSHardConstraintEnv
            policy = DRLTSPolicy(**{k: model_args[k] for k in ("embedding_dim", "n_encode_layers",
                "n_heads", "nearest_neighbors", "tanh_clipping") if k in model_args})
            env = DRLTSHardConstraintEnv(instance, n_traj=1, use_jit_mask=False, objective_config=objective)
            kwargs = {"soft_constraints": False}
        if not args.checkpoint:
            sampled = rollout(policy, [env], decode_type="sampling", max_steps=4, seed=args.seed, **kwargs)
            loss = (sampled.training_cost.detach() * sampled.log_likelihood).mean()
    stats = {}
    if args.checkpoint:
        key = "model_state_dict" if args.model == "terran" else "model"
        policy.load_state_dict(checkpoint[key], strict=True)
    else:
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        if norm.item() == 0:
            raise ValueError("zero gradient in smoke step")
        torch.optim.Adam(policy.parameters(), lr=1e-5).step()
        stats = {"loss": float(loss.detach()), "grad_norm": float(norm)}
    policy.eval()
    with torch.no_grad():
        if args.model == "terran":
            obs, info = env.reset(seed=args.seed)
            for _ in range(len(task.nodes) * 4):
                action, _ = policy(stack_observations([obs]))
                obs, _, done, truncated, info = env.step(action.reshape(-1).tolist())
                if np.all(done | truncated):
                    break
            routes = info["routes"][0]
        else:
            result = rollout(policy, [env], decode_type="greedy", max_steps=len(task.nodes)*4,
                             seed=args.seed, compute_log_likelihood=False, **kwargs)
            routes = result.infos[0]["routes"][0]
    try:
        replay = evaluate(task, routes)
    except InvalidRoute as exc:
        replay = {"invalid_reason": str(exc)}
    return dict(instance_id=instance.instance_id, model=args.model, seed=args.seed,
                view="evrptw", sha256=file_hash(args.instance),
                mode="checkpoint_inference" if args.checkpoint else "random_gradient_smoke",
                checkpoint_sha256=file_hash(args.checkpoint) if args.checkpoint else None, **stats,
                routes=routes, replay=replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["terran", "lin", "chen"])
    parser.add_argument("instance", type=Path)
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(run(parser.parse_args()), allow_nan=False))

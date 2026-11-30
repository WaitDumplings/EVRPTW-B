"""Time a fixed prefix of the team's serial, independent candidate validation."""
import time

import torch

from ev_profile import OBJ, audit, native, read_case, sync


def validate(rec, manifest):
    args = rec.args
    m = args.model
    family = {"lin": "EVRPTW_RL", "chen": "DRL_TS", "terran": "TERRAN"}[m]
    module = native(family + (".eval_stage2" if m == "terran" else ".eval"))
    protocol = native("common.candidate_protocol")
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    if m == "lin":
        policy = module.EVRPTWRLPolicy(embedding_dim=128, structure2vec_rounds=3, graph_aggregation="sum")
    elif m == "chen":
        policy = module.DRLTSPolicy(embedding_dim=128, n_encode_layers=2, n_heads=8, nearest_neighbors=10, tanh_clipping=10)
    else:
        policy = module.Agent(embedding_dim=256, n_encode_layers=3, tanh_clipping=15, device=args.device)
    policy.to(args.device).eval()
    sync(args.device)
    training_eval = args.mode == "trainval"
    terran_training_eval = training_eval and m == "terran"
    rec.config.update(native_evaluation_module=module.__file__, random_initialization_seconds=time.perf_counter()-start,
                      native_candidate_budget=100, sampled_candidate_prefix=args.measured, chunk=1,
                      decode="sampling", initialization="random; timing pilot only",
                      verifier_time_source="raw.running_time_shortest_matrix_s=public shortest_distance_time_s")
    if training_eval:
        rec.config.update(native_candidate_budget=100 if terran_training_eval else 1,
                          sampled_candidate_prefix=None, decode="sampling" if terran_training_eval else "greedy",
                          evaluation_source=native("TERRAN.trainer" if m=="terran" else "common.protocol_entrypoints").__file__,
                          max_steps=180 if terran_training_eval else 666,
                          environments_per_gpu_batch=1, parallel_trajectories=100 if terran_training_eval else 1,
                          selection="native minimum verified distance and public road replay")

    def solve(inst, seed):
        if m == "lin":
            env = module.make_envs([inst], n_traj=1, info_level="light" if training_eval else "full", objective_config=OBJ)[0]
        else:
            env_class = module.make_terran_env if m == "terran" else module.DRLTSHardConstraintEnv
            env = env_class(instance=inst, n_traj=100 if terran_training_eval else 1, reward_mode="distance",
                            charging_mode="station_power_full", matrix_mode="canonical",
                            info_level="light" if training_eval and m=="chen" else "full", objective_config=OBJ)
        horizon = (180 if m=="terran" else 666) if training_eval else env.unwrapped.max_steps
        with torch.no_grad():
            if m == "terran":
                result = module.rollout_eval_batch(policy, [env], decode_mode="sample", max_steps=horizon,
                          device=args.device, seed=seed, include_routes=True, return_final_info=True)[0]
                return result["_final_info"], result["runtime_s"]
            kw = {"soft_constraints": False} if m == "chen" else {}
            if training_eval:
                kw["compute_log_likelihood"] = False
            result = module.rollout(policy, [env], decode_type="greedy" if training_eval else "sampling",
                                    seed=seed, max_steps=horizon, **kw)
            if training_eval:
                native("common.protocol_entrypoints")._finalize_validation_result([env], result)
            return result.infos[0], result.runtime_s

    for i, row in enumerate([manifest["train"][0], *manifest["val"]], start=-1):
        sync(args.device)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        task, inst = read_case(row)
        t1 = time.perf_counter()
        if training_eval:
            info, _ = solve(inst, args.seed + 910000000 + max(0,i))
            selection_start = time.perf_counter()
            chosen, routes, verifier = module.select_min_verified_objective(inst, info, OBJ)
            selection_s = time.perf_counter() - selection_start
            cases = [audit(task, inst, info, routes, chosen)]
            cases[0].update(selected=chosen, native_verified=bool(verifier["passed"]),
                            native_success_count=int(sum(info["success"])),native_violations=verifier["violations"])
            prefix = len(info["success"])
        else:
            prefix = 1 if i < 0 else args.measured
            batch = protocol.independent_candidate_batch([inst], candidate_count=prefix, candidate_chunk_size=1,
                        base_seed=args.seed, instance_offset=max(0, i), solve_one=solve)
            info = batch.infos[0]
            cases = [audit(task, inst, info, info["routes"][j], j) for j in range(prefix)]
            selection_start = time.perf_counter()
            chosen, _, verifier = module.select_min_verified_objective(inst, info, OBJ)
            selection_s = time.perf_counter() - selection_start
            cases[chosen].update(selected=chosen,native_verified=bool(verifier["passed"]),
                                 native_violations=verifier["violations"])
        sync(args.device)
        elapsed = time.perf_counter() - t1
        rec.history.append(dict(warmup=i<0, city=row["city"], candidates=prefix, read_s=t1-t0,
                                candidates_with_replay_s=elapsed, selection_s=selection_s, cases=cases,
                                peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else 0))
        rec.save(status="running")
    rows = rec.history[1:]
    rec.config["estimated_300_seconds"] = 300 * sum(
        r["read_s"] + r["selection_s"] + (r["candidates_with_replay_s"]-r["selection_s"]) *
        (1 if training_eval else 100/r["candidates"]) for r in rows
    )/len(rows)

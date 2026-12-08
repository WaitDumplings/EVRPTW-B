"""Sample the frozen Cus100 EV policies and replay every exported route on the public road graph."""
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from learning.resources.ev_profile import OBJ, as_legacy, native
from learning.resources.ev_distance import public_distance_contract
from replay import InvalidRoute, evaluate as road_replay
from runtime import load_view


CANDIDATES = {"lin-evrptw": 100, "chen-evrptw": 1280, "terran-evrptw": 100}
MODULES = {"lin-evrptw": "EVRPTW_RL.eval", "chen-evrptw": "DRL_TS.eval",
           "terran-evrptw": "TERRAN.eval_stage2"}


class ReplayNodes:
    """Materialize the immutable Arrow node table once for the shared reference replayer."""
    def __init__(self, nodes):
        self.rows = nodes.to_pylist()

    def to_pylist(self):
        return self.rows


class Evaluator:
    def __init__(self, job, checkpoint, device, candidate_batch):
        self.job = job
        self.device = torch.device(device)
        self.total = CANDIDATES[job]
        self.candidate_batch = int(candidate_batch)
        if not 1 <= self.candidate_batch <= self.total:
            raise ValueError(f"candidate batch must be between 1 and {self.total}")
        self.module = native(MODULES[job])
        # A campaign checkpoint includes the training RNG (NumPy) and optimizer.
        # The caller checks its release SHA-256 before trusted deserialization.
        packet = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if packet["job"] != job:
            raise ValueError(f"wrong checkpoint for {job}")
        state = packet["model_and_optimizer"]
        if state["config"]["objective"] != OBJ:
            raise ValueError("checkpoint objective differs from canonical public road distance")
        cfg = state["config"]["trainer_config"]
        if job == "chen-evrptw":
            if packet["state"]["epoch"] <= 50:
                raise ValueError("the Chen best policy must come from the hard stage")
            keys = ("embedding_dim", "n_encode_layers", "n_heads", "nearest_neighbors", "tanh_clipping")
            self.policy = self.module.DRLTSPolicy(**{k: cfg[k] for k in keys})
        elif job == "lin-evrptw":
            keys = ("embedding_dim", "structure2vec_rounds", "graph_aggregation")
            self.policy = self.module.EVRPTWRLPolicy(**{k: cfg[k] for k in keys})
        else:
            self.policy = self.module.Agent(**cfg["model"], device=self.device)
        self.policy.load_state_dict(state["model"], strict=True)
        self.policy.to(self.device).eval()
        self.synchronize()

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def sample(self, inst, count, seed):
        # Environment reset and Torch sampling use the same frozen per-chunk seed.
        torch.manual_seed(seed)
        if self.job == "lin-evrptw":
            env = self.module.make_envs([inst], n_traj=count, info_level="light", objective_config=OBJ)[0]
        else:
            factory = self.module.make_terran_env if self.job == "terran-evrptw" else self.module.DRLTSHardConstraintEnv
            env = factory(instance=inst, n_traj=count, reward_mode="distance", matrix_mode="canonical",
                          charging_mode="station_power_full", info_level="light", objective_config=OBJ)
        if self.job == "terran-evrptw":
            horizon = 444
            res = self.module.rollout_eval_batch(self.policy, [env], decode_mode="sample", max_steps=horizon,
                                                device=self.device, seed=seed, include_routes=True,
                                                return_final_info=True)[0]
            info = res["_final_info"]
            routes = info["routes"]
            exhausted = info["rollout_budget_exhausted"]
        else:
            horizon = int(env.unwrapped.max_steps)
            kw = {"soft_constraints": False} if self.job == "chen-evrptw" else {}
            res = self.module.rollout(self.policy, [env], decode_type="sampling", seed=seed, max_steps=horizon,
                                      compute_log_likelihood=False, **kw)
            info = res.infos[0]
            routes = env.unwrapped.get_routes()
            exhausted = res.rollout_budget_exhausted.detach().cpu().numpy()[0]
        success = np.asarray(info["success"], dtype=bool)
        if len(routes) != count or success.shape != (count,) or np.shape(exhausted) != (count,):
            raise RuntimeError("native policy did not export one result per requested trajectory")
        return routes, success, exhausted, horizon

    @torch.no_grad()
    def evaluate(self, row, seed):
        task = load_view(Path(row["path"]), "evrptw")
        if task.info["instance_id"] != row["instance_id"] or task.info["customer_count"] != row["n"] or row["n"] != 100:
            raise ValueError("published instance ID or customer count changed")
        self.synchronize()
        start = time.perf_counter()
        inst = as_legacy(task)
        inst.raw["charging_policy"] = {"charging_power_derating_factor": 1.0}
        inst.raw["running_time_shortest_matrix_s"] = task.matrices["shortest_distance_time_s"]
        batches = []
        with public_distance_contract():
            for offset in range(0, self.total, self.candidate_batch):
                count = min(self.candidate_batch, self.total-offset)
                batches.append(self.sample(inst, count, seed+offset))
        self.synchronize()
        replay_start = time.perf_counter()
        replay_task = SimpleNamespace(nodes=ReplayNodes(task.nodes), info=task.info, matrices=task.matrices)
        best = None
        feasible = 0
        attempted = 0
        winner = None
        winner_native = None
        best_routes = []
        horizon = batches[0][3]
        native_count = 0
        exhausted_count = 0
        for routes, native_success, exhausted, max_steps in batches:
            if horizon != max_steps:
                raise RuntimeError("candidate chunks have inconsistent horizons")
            native_count += int(native_success.sum())
            exhausted_count += int(np.count_nonzero(exhausted))
            for local, result_routes in enumerate(routes):
                index = attempted
                attempted += 1
                try:
                    checked = road_replay(replay_task, result_routes)
                except InvalidRoute:
                    continue
                feasible += 1
                if best is None or checked["distance_m"] < best["distance_m"]:
                    best = checked
                    best_routes = [[int(n) for n in route] for route in result_routes]
                    winner = index
                    winner_native = bool(native_success[local])
        if attempted != self.total:
            raise RuntimeError("incomplete candidate search")
        return dict(feasible=best is not None, routes=best_routes, distance_m=best["distance_m"] if best else None,
                    vehicles=best["vehicles"] if best else None, charging_stops=best["charging_visits"] if best else None,
                    attempts=attempted, feasible_candidates=feasible, inference_s=replay_start-start,
                    replay_s=time.perf_counter()-replay_start, selected_candidate=winner,
                    selected_native_success=winner_native, native_successes=native_count,
                    budget_exhausted=exhausted_count, max_steps=horizon, inference_batch=self.candidate_batch)


def build(job, checkpoint: Path, *, device="cuda", candidate_batch: int):
    return Evaluator(job, checkpoint, device, candidate_batch)

"""Cus100 native POMO, RF-TE, RRNCO and RADAR test decoding on released road views."""
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from adapters.paths import DEPS
from learning.campaign.worker import seed_all
from learning.resources import road
from runtime import file_hash, load_view


class _ReplayNodes:
    """Materialize unchanged source rows once for replay.evaluate across all candidates."""

    def __init__(self, nodes):
        self.rows = nodes.to_pylist()

    def to_pylist(self):
        return self.rows


class CVEvaluator:
    def __init__(self, job, checkpoint, device, candidate_batch):
        self.model, self.view = job.rsplit("-", 1)
        if job not in ("pomo-cvrp", "rf-cvrp", "rf-vrptw", "rrnco-cvrp", "rrnco-vrptw",
                       "rrnco-radar-cvrp", "rrnco-radar-vrptw", "matnet-radar-cvrp"):
            raise ValueError(f"unsupported Cus100 job {job}")
        if str(device) != "cuda" or torch.cuda.device_count() != 1:
            raise ValueError("use a single visible GPU, with device=cuda")
        self.starts = 101 if self.view == "cvrp" and self.model in ("rrnco", "rrnco-radar") else 100
        self.augmentations = 1 if self.model == "matnet-radar" else 8
        self.candidates = self.starts * self.augmentations
        if candidate_batch != self.candidates:
            raise ValueError(f"{job} uses one native group of {self.candidates} candidates")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        seed_all(1234)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.is_pr = self.model in ("pomo", "rf")
        if self.is_pr:
            from learning.campaign.pr import PUBLISHED
            from learning.resources.pomo_batch import PomoRunner
            from learning.resources.rf_batch import RfRunner
            rel, sha = PUBLISHED[self.model]
            if file_hash(DEPS / "learning" / rel) != sha:
                raise ValueError(f"source initialization checkpoint differs for {job}")
            cls = PomoRunner if self.model == "pomo" else RfRunner
            self.runner = cls(DEPS / "learning", self.view, device, customers=100, starts=self.starts)
            policy = self.runner.model if self.model == "pomo" else self.runner.policy
        else:
            from learning.campaign.road import build as build_road
            adapter = build_road(job, 1234, [])
            # Training may use the stable logaddexp patch; all accepted road assessments
            # use the author's evaluation decoder for the entire test rollout.
            adapter.decoder.forward = adapter.evaluation_forward
            self.runner = adapter.runner
            policy = self.runner.policy
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["job"] != job:
            raise ValueError(f"best checkpoint belongs to {state['job']}, expected {job}")
        policy.load_state_dict(state["model_and_optimizer"]["policy"], strict=True)
        policy.eval()

    def evaluate(self, row, seed):
        tick = perf_counter()
        path = Path(row["path"])
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"source file checksum mismatch for {row['instance_id']}")
        task = load_view(path, self.view)
        if (task.info["instance_id"] != row["instance_id"] or row["n"] != 100
                or task.info["customer_count"] != 100
                or task.nodes["node_idx"].to_pylist() != list(range(101))):
            raise ValueError(f"invalid Cus100 identity or source node order for {row['instance_id']}")
        read_s = perf_counter() - tick
        seed_all(seed)
        torch.cuda.synchronize()
        tick = perf_counter()
        try:
            with torch.no_grad():
                if self.is_pr:
                    actions, reward, scale, _ = self.runner.batch([task], train=False)
                    actions = torch.from_numpy(np.asarray(actions))
                    metres = torch.from_numpy(-np.asarray(reward, dtype=np.float64) * scale[:, None])
                else:
                    actions, metres, _ = self.runner.rollout([task], train=False)
                    actions, metres = actions.cpu(), metres.cpu()
        except ValueError as exc:
            # The formal adapter rejects these conditions before the policy can
            # construct any complete plan. Preserve the actual count (zero).
            if not self.is_pr or str(exc) not in (
                "forced POMO start exceeds capacity", "native RF forced first starts include an infeasible customer",
                "unserved customer cannot be served from depot",
            ):
                raise
            torch.cuda.synchronize()
            return dict(feasible=False, routes=[], distance_m=None, vehicles=None, charging_stops=None,
                        attempts=0, feasible_candidates=0, inference_s=perf_counter()-tick,
                        replay_s=0.0, read_s=read_s, native_rejection=str(exc))
        torch.cuda.synchronize()
        inference_s = perf_counter() - tick
        if actions.shape[:2] != (1, self.candidates) or metres.shape != (1, self.candidates):
            raise ValueError(f"native candidate output shape mismatch: {actions.shape}, {metres.shape}")
        tick = perf_counter()
        replay_task = SimpleNamespace(info=task.info, nodes=_ReplayNodes(task.nodes), matrices=task.matrices)
        audit = road.audit([replay_task], [row], actions, metres, all_replays=True)[0]
        if audit["replayed"] != self.candidates:
            raise RuntimeError("some native candidates were not replayed")
        best = audit["selected"]
        return dict(feasible=best is not None, routes=best["routes"] if best else [],
                    distance_m=best["distance_m"] if best else None, vehicles=best["vehicles"] if best else None,
                    charging_stops=None, attempts=audit["replayed"], feasible_candidates=audit["feasible_candidates"],
                    inference_s=inference_s, replay_s=perf_counter()-tick, read_s=read_s,
                    invalid_reason=audit["first_failure"], native_winner_feasible=audit["native_winner_feasible"],
                    max_reward_error_m=audit["max_reward_error_m"])


def build(job, checkpoint: Path, *, device="cuda", candidate_batch: int):
    return CVEvaluator(job, checkpoint, device, candidate_batch)

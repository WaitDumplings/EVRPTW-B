"""Rank-zero RF-TE validation with the scratch campaign's replay and best rule."""
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from learning.campaign.protocol import VAL_SEED
from learning.campaign.worker import choose_best, rng_state, seed_all, set_rng
from learning.resources.pomo_rf_measure import check_batch
from runtime import file_hash, load_view

__all__ = ["validate", "choose_best"]

STARTS = 500
VIEWS = 8


def _decode(runner, row, seed):
    path = Path(row["path"])
    if file_hash(path) != row["sha256"]:
        raise ValueError(f"Changed validation input {row['instance_id']}")
    task = load_view(path, "cvrp")
    if (task.info["instance_id"] != row["instance_id"]
            or task.info["customer_count"] != STARTS
            or task.nodes["node_idx"].to_pylist() != list(range(STARTS + 1))):
        raise ValueError(f"Unexpected validation input or node order for {row['instance_id']}")

    identity = dict(instance_id=row["instance_id"], city=row["city"],
                    input_sha256=row["sha256"], seed=seed)
    seed_all(seed)
    try:
        actions, rewards, scales, _ = runner.batch([task], train=False)
    except ValueError as exc:
        if str(exc) not in ("native RF forced first starts include an infeasible customer",
                            "unserved customer cannot be served from depot"):
            raise
        return dict(**identity, feasible=False, routes=[], distance_m=None, vehicles=None,
                    attempts=0, feasible_candidates=0, reason=str(exc))

    # Native RF output is ordered by view, then start within each view.
    first_nodes = actions[0, :, 0].reshape(VIEWS, STARTS)
    if not np.all(np.sort(first_nodes, axis=1) == np.arange(1, STARTS + 1)):
        raise ValueError("RF validation did not visit each customer as a first start per view")
    # Independently audit all candidates on the original directed matrix and
    # capacity mask, then replay the shortest feasible route with replay.evaluate.
    case, = check_batch([task], [row], actions, rewards, scales, best_feasible=True)
    replay = case.get("replay", {})
    return dict(**identity, feasible=case["feasible"],
                routes=case["route"] if case["feasible"] else [],
                distance_m=replay.get("distance_m"), vehicles=replay.get("vehicles"),
                attempts=case["candidates"], feasible_candidates=case["feasible_candidates"],
                max_reward_error_m=case["max_reward_error_m"], matrix_sha256=case["matrix_sha256"],
                reason=None if case["feasible"] else "No feasible RF candidate")


@torch.no_grad()
def validate(runner, rows):
    """Decode one instance at a time, preserving training mode and all RNG states."""
    if (runner.timed or runner.starts != STARTS or runner.model.num_augment != VIEWS
            or runner.policy.test_decode_type != "multistart_greedy"):
        raise ValueError("Expected RF-TE CVRP with 500 greedy starts and 8 views")
    start = time.perf_counter()
    state = rng_state()
    training = runner.model.training
    try:
        records = [_decode(runner, row, VAL_SEED + i) for i, row in enumerate(rows)]
    finally:
        runner.model.train(training)
        set_rng(state)
    distances = [record["distance_m"] / 1000 for record in records if record["feasible"]]
    return dict(rows=records, val_count=len(records), feasible=len(distances),
                mean_km=statistics.fmean(distances) if distances else None,
                seconds=time.perf_counter() - start,
                budget=dict(decode="greedy", starts=STARTS, augment=VIEWS, candidates=STARTS * VIEWS))

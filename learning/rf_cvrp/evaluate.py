"""Evaluate a completed RF-TE run with native GPU decoding and bounded CPU road replay."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from statistics import fmean
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from learning.campaign.protocol import SEED, VAL_SEED, atomic, digest, dump, read
from learning.cus100_test.protocol import check_record
from .data import INDEX_SHA256, REVISION, index_manifest, test_rows
from .reader import read_instance


NATIVE_REJECTIONS = {"native RF forced first starts include an infeasible customer",
                     "unserved customer cannot be served from depot"}


def selected(run, data):
    meta, best, done = (read(run / f"{name}.json") for name in ("run", "best", "complete"))
    cfg = meta["config"]
    n = cfg["trainer"]["customer_count"]
    if (n not in (500, 1000) or cfg["job"] != f"rf-te-cvrp-cus{n}" or cfg["smoke"]
            or cfg["initialization"] != "scratch" or cfg["seed"] != SEED
            or done["epochs"] != cfg["epochs"] or done["epochs"] != 1000
            or not (done["run_id"] == best["run_id"] == meta["run_id"])
            or done["best"] != best or best["epoch"] not in cfg["validation_epochs"]
            or digest(run / "best.pt") != best["sha256"]):
        raise ValueError("Expected the validation-selected checkpoint of a complete RF-TE job")
    manifest = index_manifest(data, n)
    for key in ("revision", "index_sha256", "manifest_sha256"):
        if manifest[key] != cfg[key]:
            raise ValueError(f"Dataset differs from training: {key}")
    identity = dict(job="rf-cvrp", view="cvrp", n=n, run_id=meta["run_id"], epoch=best["epoch"],
                    checkpoint_sha256=best["sha256"], revision=REVISION, index_sha256=INDEX_SHA256,
                    starts=n, augmentations=8, expected_attempts=8*n, decode="multistart_greedy")
    return identity, manifest


def init_gpu(devices, run, identity):
    # One model per process. Spawn before importing torch so each process sees just its GPU.
    global runner, hardware
    os.environ["CUDA_VISIBLE_DEVICES"] = devices.get()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from adapters.paths import DEPS
    from learning.campaign.worker import seed_all
    from learning.resources.rf_batch import RfRunner

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed_all(SEED)
    n = identity["n"]
    props = torch.cuda.get_device_properties(0)
    hardware = dict(gpu_uuid="GPU-" + str(props.uuid).removeprefix("GPU-"), gpu_name=props.name)
    runner = RfRunner(DEPS / "learning", "cvrp", "cuda:0", customers=n, starts=n, initialization="scratch")
    if n == 1000:
        from learning.rf_cus1000.capacity import visit
        runner.env.visit = visit
        torch.utils.deterministic.fill_uninitialized_memory = False
    path = run / "best.pt"
    if digest(path) != identity["checkpoint_sha256"]:
        raise ValueError("best.pt changed after selection")
    packet = torch.load(path, map_location="cpu", weights_only=False)
    if (packet["run_id"] != identity["run_id"] or packet["config"] != read(run / "run.json")["config"]
            or packet["state"]["epoch"] != identity["epoch"] + 1 or packet["state"]["offset"] != 0):
        raise ValueError("Checkpoint identity or validation boundary mismatch")
    runner.policy.load_state_dict(packet["trainer"]["policy"], strict=True)
    runner.model.eval()
    if runner.policy.test_decode_type != "multistart_greedy" or runner.model.num_augment != 8:
        raise ValueError("Unexpected RF evaluation budget")


def task_for(row):
    # The benchmark runtime caches its reader on import. Select the size per case.
    import pyarrow
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    path = Path(row["path"])
    if digest(path) != row["sha256"]:
        raise ValueError(f"Changed input: {path}")
    task = read_instance(path, "cvrp", customers=row["n"])
    if (any(task.info[k] != row[k] for k in ("instance_id", "city", "split"))
            or task.info["customer_count"] != row["n"]
            or task.nodes["node_idx"].to_pylist() != list(range(row["n"] + 1))):
        raise ValueError(f"Wrong instance or node order: {path}")
    return task


def decode(row):
    import torch
    from learning.campaign.worker import seed_all
    tick = perf_counter()
    task = task_for(row)
    stats = dict(**hardware, read_s=perf_counter() - tick)
    seed_all(row["seed"])
    torch.cuda.synchronize()
    tick = perf_counter()
    try:
        with torch.no_grad():
            actions, reward, scale, _ = runner.batch([task], train=False)
    except ValueError as exc:
        if str(exc) not in NATIVE_REJECTIONS:
            raise
        torch.cuda.synchronize()
        stats.update(native_rejection=str(exc), inference_s=perf_counter() - tick)
        return stats, None, None
    torch.cuda.synchronize()
    stats["inference_s"] = perf_counter() - tick
    n = row["n"]
    metres = -reward.astype(np.float64) * scale[:, None]
    if (actions.shape[:2] != (1, 8*n) or metres.shape != (1, 8*n) or not np.isfinite(metres).all()
            or actions.min() < 0 or actions.max() > n or not np.issubdtype(actions.dtype, np.integer)
            or not np.all(np.sort(actions[0, :, 0].reshape(8, n), axis=1) == np.arange(1, n + 1))):
        raise ValueError(f"Invalid candidates for {row['instance_id']}")
    # All source indices fit in int16. Transfer the original order without padding or pruning.
    actions = actions.astype(np.int16)
    stats.update(actions_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
                 costs_sha256=hashlib.sha256(metres.tobytes()).hexdigest())
    return stats, actions, metres


def init_cpu():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1)


def replay_all(row, stats, actions, metres):
    import torch
    from learning.cus100_test.cv import _ReplayNodes
    from learning.resources.road import audit

    if actions is None:
        return dict(**stats, attempts=0, feasible_candidates=0, replay_s=0., feasible=False,
                    routes=[], vehicles=None, distance_m=None)
    task = task_for(row)
    tick = perf_counter()
    view = SimpleNamespace(info=task.info, nodes=_ReplayNodes(task.nodes), matrices=task.matrices)
    result, = audit([view], [row], torch.from_numpy(actions), torch.from_numpy(metres), all_replays=True)
    winner = result["selected"]
    return dict(**stats, replay_s=perf_counter()-tick, attempts=result["replayed"],
                feasible_candidates=result["feasible_candidates"], matrix_sha256=result["source_matrix_sha256"],
                max_reward_error_m=result["max_reward_error_m"], feasible=winner is not None,
                routes=winner["routes"] if winner else [], vehicles=winner["vehicles"] if winner else None,
                distance_m=winner["distance_m"] if winner else None)


def pipeline(args, identity, todo):
    """Bound the number of candidate arrays held while replay catches up."""
    ctx = multiprocessing.get_context("spawn")
    devices = ctx.Queue()
    slots = args.devices * args.workers_per_gpu
    for device in slots:
        devices.put(device)
    with (ProcessPoolExecutor(len(slots), mp_context=ctx, initializer=init_gpu,
                              initargs=(devices, args.run, identity)) as gpu,
          ProcessPoolExecutor(args.replay_workers, mp_context=ctx, initializer=init_cpu) as cpu):
        jobs = {}
        remaining = iter(todo)
        while True:
            while len(jobs) < len(slots) + 2 * args.replay_workers:
                item = next(remaining, None)
                if item is None:
                    break
                jobs[gpu.submit(decode, item[0])] = (item, True)
            if not jobs:
                return
            finished, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for future in finished:
                item, decoding = jobs.pop(future)
                if decoding:
                    jobs[cpu.submit(replay_all, item[0], *future.result())] = (item, False)
                else:
                    yield item, future.result()


def check(record, fields):
    if record.get("native_rejection"):
        if (record["native_rejection"] not in NATIVE_REJECTIONS or record["attempts"] != 0
                or record["expected_attempts"] != fields["expected_attempts"] or record["feasible"]):
            raise ValueError("Invalid native rejection")
        fields = dict(fields, expected_attempts=0)
        record = dict(record, expected_attempts=0)
    check_record(record, fields)
    if record["attempts"] and any(len(record[key]) != 64 for key in (
            "matrix_sha256", "costs_sha256", "actions_sha256")):
        raise ValueError("Missing input or candidate digest")


def evaluate(args):
    from replay import evaluate as replay_winner
    identity, manifest = selected(args.run, args.data)
    marker = args.out / "identity.json"
    if marker.exists():
        if read(marker) != identity:
            raise ValueError("This output directory belongs to a different RF-TE run or checkpoint")
    else:
        if any(p.name != "evaluate.lock" for p in args.out.iterdir()):
            raise ValueError("New evaluation requires an empty output directory")
        dump(marker, identity)
    groups, todo = {}, []
    for split in args.splits:
        if split == "val":
            rows = [dict(r, ordinal=i, seed=VAL_SEED+i) for i, r in enumerate(manifest["val"][:4])]
        else:
            rows = test_rows(args.data, identity["n"], split, manifest["cities"])
        expected = {r["instance_id"] + ".json" for r in rows}
        if len(expected) != len(rows) or any(
                p.name not in expected for p in (args.out / split / "cases").glob("*.json")):
            raise ValueError(f"Unexpected case IDs in {split}")
        groups[split] = []
        for row in rows:
            fields = dict(identity, **{k: row[k] for k in (
                "instance_id", "city", "split", "ordinal", "seed", "sha256", "solver_input_sha256")})
            path = args.out / split / "cases" / (row["instance_id"] + ".json")
            item = (row, fields, path)
            groups[split].append(item)
            if path.exists():
                check(read(path), fields)
            else:
                todo.append(item)
    if todo:
        for i, ((row, fields, path), result) in enumerate(pipeline(args, identity, todo), 1):
            record = dict(**fields, **result)
            check(record, fields)
            dump(path, record)
            if i % 20 == 0 or i == len(todo):
                print(f"Replayed {i}/{len(todo)} new cases", flush=True)
    for split, items in groups.items():
        records = []
        for row, fields, path in items:
            record = read(path)
            check(record, fields)
            task = task_for(row)
            if record["attempts"] and record["matrix_sha256"] != hashlib.sha256(
                    task.matrices["shortest_distance_m"].tobytes()).hexdigest():
                raise ValueError(f"Matrix checksum mismatch: {path}")
            if record["feasible"]:
                rep = replay_winner(task, record["routes"])
                if rep["distance_m"] != record["distance_m"] or rep["vehicles"] != record["vehicles"]:
                    raise ValueError(f"Winner replay mismatch: {path}")
            records.append(record)
        if split == "val":
            report = read(args.run / "validation" / f"{identity['epoch']:04d}.json")
            for r, ref in zip(records, report["rows"][:4], strict=True):
                if any(r[k] != ref[k] for k in ("instance_id", "routes", "distance_m", "vehicles", "seed")):
                    raise ValueError(f"Validation parity failed: {r['instance_id']}")
        winners = [r for r in records if r["feasible"]]
        summary = dict(identity, split=split, count=len(records), feasible=len(winners),
                       mean_km=fmean(r["distance_m"]/1000 for r in winners) if winners else None,
                       mean_vehicles=fmean(r["vehicles"] for r in winners) if winners else None,
                       mean_inference_s=fmean(r["inference_s"] for r in records),
                       mean_replay_s=fmean(r["replay_s"] for r in records),
                       attempts=sum(r["attempts"] for r in records))
        atomic(args.out / split / "records.jsonl", b"".join(
            (json.dumps(r, allow_nan=False) + "\n").encode() for r in records))
        dump(args.out / split / "summary.json", summary)
        print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed local run containing best.pt")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--replay-workers", type=int, default=4)
    parser.add_argument("--splits", nargs="+", choices=("test1", "test2", "val"), default=["test1", "test2"],
                        help="val checks the first four validation winners against the training report")
    args = parser.parse_args()
    args.devices = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")]
    if (not all(args.devices) or len(set(args.devices)) != len(args.devices)
            or min(args.workers_per_gpu, args.replay_workers) < 1 or len(set(args.splits)) != len(args.splits)):
        parser.error("Specify distinct visible devices and splits and positive worker counts")
    args.data = args.data.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "evaluate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args)


if __name__ == "__main__":
    main()

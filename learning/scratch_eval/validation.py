"""Evaluate one scheduled checkpoint in its own process and its own RNG streams."""
import argparse
from importlib import import_module
import math
from pathlib import Path
import statistics
import time

from .protocol import (OWNER, TRAIN_VAL, atomic, budget, check, checkpoint_meta, expect,
                       identity, read, sha, train_val_manifest)


def validate_rows(adapter, job, rows, ckpt):
    from learning.campaign.worker import seed_all
    from replay import InvalidRoute, evaluate
    from runtime import load_view

    settings = budget(job, "val")
    result = []
    for i, row in enumerate(rows):
        seed = 5678 + i
        path = Path(row["path"])
        check(sha(path) == row["sha256"], f"changed validation input {path}")
        seed_all(seed)
        native = adapter.validate(row, seed)
        expect(native, {"instance_id": row["instance_id"]}, "validation decode")
        attempts = native.get("candidates", 0)
        if attempts == 0:
            check(not native["feasible"] and native.get("reason"), "incomplete native validation")
        else:
            check(attempts == settings["candidates"], "validation candidate budget changed")
        if "horizon" in native:
            check(native["horizon"] == settings["max_steps"], "validation horizon changed")
        task = load_view(path, job.rsplit("-", 1)[1])
        expect(task.info, {"instance_id": row["instance_id"], "customer_count": 100}, "validation input")
        routes = native.get("routes") or []
        try:
            rep = evaluate(task, routes)
        except InvalidRoute as exc:
            check(not native["feasible"], f"adapter reported infeasible road route as feasible: {exc}")
            rep = {"valid": False, "reason": str(exc)}
        if rep["valid"] and native.get("distance_m") is not None:
            check(math.isclose(rep["distance_m"], native["distance_m"], rel_tol=2e-6, abs_tol=0.1),
                  "native and replayed validation distance disagree")
        result.append(dict(instance_id=row["instance_id"], city=row["city"], input_sha256=row["sha256"], seed=seed,
                           feasible=rep["valid"], routes=routes if rep["valid"] else [],
                           distance_m=rep.get("distance_m"), vehicles=rep.get("vehicles"),
                           charging_stops=rep.get("charging_visits"), reason=rep.get("reason"),
                           native_feasible=native["feasible"], native_reason=native.get("reason"),
                           attempts=attempts, native_truncated=native.get("truncated")))
    distances = [r["distance_m"]/1000 for r in result if r["feasible"]]
    return dict(**ckpt, val_count=len(result), feasible=len(distances),
                mean_km=statistics.fmean(distances) if distances else None, budget=settings, rows=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", choices=OWNER, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=TRAIN_VAL)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    from learning.campaign.protocol import family
    from learning.campaign.worker import seed_all
    import torch

    common = identity()
    start = time.perf_counter()
    check(torch.cuda.device_count() == 1, "validation requires one visible GPU")
    doc = train_val_manifest(args.manifest, args.data_root)
    packet = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt = checkpoint_meta(packet, args.job, common)
    ckpt.update(checkpoint_sha256=sha(args.checkpoint), manifest_sha256=sha(args.manifest))
    seed_all(1234)
    torch.set_num_threads(1)
    adapter = import_module("learning.campaign." + family(args.job)).build(
        args.job, 1234, doc["train"], initialization="scratch", train_epochs=1000,
        **packet.get("adapter_options", {}))
    adapter.load_state_dict(packet["model_and_optimizer"])
    del packet
    with torch.no_grad():
        report = validate_rows(adapter, args.job, doc["val"], ckpt)
    torch.cuda.synchronize()
    report.update(seconds=time.perf_counter()-start, gpu_name=torch.cuda.get_device_name(),
                  gpu_uuid=str(torch.cuda.get_device_properties(0).uuid))
    atomic(args.out, report)


if __name__ == "__main__":
    main()

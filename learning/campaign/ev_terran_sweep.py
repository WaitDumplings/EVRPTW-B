"""Compare full TERRAN rollout + PPO cycles for the Cus100 scratch release."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from learning.campaign.protocol import digest, dump, permutation, read
from learning.scratch.contract import CONFIG, ROOT, manifests, release_sha


def profile(args, sha, rows):
    import torch
    from learning.campaign.ev import build

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() not in ("NVIDIA RTX A6000", "RTX A6000"):
        raise ValueError("select one available RTX A6000 via CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    settings = dict(collection_batch=16, ppo_update_instances=args.update_instances,
                    ppo_step_chunk_size=args.time_chunk, ppo_epochs=3)
    model = build("terran-evrptw", 1234, rows, initialization="scratch", train_epochs=1000, **settings)
    model.time_ppo_phases = True
    order = permutation(len(rows), 1)
    cycles = []
    for i in range(1 + args.cycles):
        group = [rows[k] for k in order[16*i:16*(i+1)]]
        if len(group) != 16 or any(digest(Path(r["path"])) != r["sha256"] for r in group):
            raise ValueError("incomplete or modified source train batch")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        stats = model.update(group, epoch=1, step=i)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if (stats["trajectories"] != 1600 or stats["rollout_steps"] != 444
                or stats["optimizer_steps"] != 3 * 16 // args.update_instances):
            raise RuntimeError("incomplete rollout or PPO cycle")
        cycles.append(dict(index=i, warmup=i == 0, seconds=elapsed, **{k:stats[k] for k in (
            "rollout_s", "ppo_s", "loss", "reward", "loss_components", "trajectories", "rollout_steps",
            "ppo_epochs", "optimizer_steps", "parameter_delta", "rollout_storage_device", "instance_ids")},
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
    measured = cycles[1:]
    device = torch.cuda.get_device_properties(0)
    return dict(status="ok", release_sha=sha, settings=settings, gpu_name=device.name, gpu_uuid=str(device.uuid),
                gpu_total_mib=device.total_memory/2**20, measured_instances=len(measured)*16,
                instances_per_second=len(measured)*16 / sum(r["seconds"] for r in measured),
                peak_allocated_mib=max(r["peak_allocated_mib"] for r in cycles),
                peak_reserved_mib=max(r["peak_reserved_mib"] for r in cycles), cycles=cycles)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--deps", type=Path)
    ap.add_argument("--manifest", type=Path, help="optional check against the manifest pinned in the tag")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--time-chunk", type=int, default=64)
    ap.add_argument("--cycles", type=int, default=3, help="measured cycles after one warmup cycle")
    ap.add_argument("--update-instances", type=int, choices=(4,8,16), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.cycles <= 0 or (args.cycles+1)*16 > 10000 or args.time_chunk <= 0:
        ap.error("choose a positive chunk and 1–624 measured cycles")
    if args.deps:
        os.environ["EVB_DEPS"] = str(args.deps.resolve(strict=True))
        os.environ["EVRPTWD_READER"] = str(args.deps.resolve() / "learning/EVRPTW-D-HF")
    sha = release_sha()
    cfg = read(CONFIG)
    if args.manifest is not None and digest(args.manifest) != cfg["manifest_sha256"]:
        raise ValueError("manually supplied data manifest differs from the release")
    rows = manifests(args.data_root.resolve())["train"]
    if args.update_instances:
        import torch
        try:
            result = profile(args, sha, rows)
        except torch.OutOfMemoryError as exc:
            result = dict(status="oom", update_instances=args.update_instances, error=str(exc))
        dump(args.out, result)
        return

    out = args.out.resolve()
    work = out.parent / (out.stem+"-trials")
    work.mkdir(parents=True, exist_ok=True)
    trials = []
    for size in (4, 8, 16):
        target = work / f"update-{size}.json"
        cmd = [sys.executable, "-B", "-u", "-m", __spec__.name, "--out", str(target),
               "--data-root", str(args.data_root.resolve()), "--cycles", str(args.cycles),
               "--time-chunk", str(args.time_chunk), "--update-instances", str(size)]
        log = work / f"update-{size}.log"
        with log.open("w") as f:
            ret = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if ret.returncode:
            raise RuntimeError(f"TERRAN update batch {size} failed, see {log}")
        trials.append(read(target))

    eligible = [r for r in trials if r["status"] == "ok" and math.isfinite(r["instances_per_second"])]
    if not eligible:
        raise RuntimeError(f"all three update sizes ran out of memory; see {work}")
    if len({r["gpu_uuid"] for r in eligible}) != 1:
        raise RuntimeError("trials ran on different GPUs")
    ids = [[c["instance_ids"] for c in r["cycles"]] for r in eligible]
    if any(v != ids[0] for v in ids):
        raise RuntimeError("training samples differ across trials")
    best = max(eligible, key=lambda r: (r["instances_per_second"], -r["peak_reserved_mib"], -r["peak_allocated_mib"]))
    dump(out, dict(schema="terran-cycle-v2", release_sha=sha, manifest_sha256=cfg["manifest_sha256"],
                   gpu_name=best["gpu_name"], gpu_uuid=best["gpu_uuid"], train_seed=1234,
                   trajectories_per_instance=100, max_steps=444, candidates=trials, selected=best["settings"],
                   selection_rule="highest measured instances/s over full cycles; equal throughput uses lower peak reserved then allocated"))
    print(json.dumps(dict(selected=best["settings"], receipt=str(out)), indent=2))


if __name__ == "__main__":
    main()

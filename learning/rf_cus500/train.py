"""Rank-zero publication and exact-cursor restart for the Cus500 RF-TE job."""
from contextlib import ExitStack
import csv
import fcntl
import io
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

import torch
import torch.distributed as dist

from learning.campaign.protocol import ROOT, SEED, atomic, digest, dump, permutation, read, sync_directory
from learning.campaign.worker import alias, rng_state, set_rng, write_checkpoint
from .data import manifests
from .parallel import Workers
from .validation import choose_best, validate


EPOCHS = 1000
VALIDATIONS = (250, 500, 750, 1000)
TRAIN_SIZE = 2000


def configuration(args, workers, trainer, data):
    return dict(job="rf-te-cvrp-cus500", initialization="scratch", seed=SEED,
                smoke=args.smoke, epochs=EPOCHS, validation_epochs=list(VALIDATIONS),
                train_count=len(data["train"]), val_count=len(data["val"]),
                revision=data["revision"], index_sha256=data["index_sha256"],
                manifest_sha256=data["manifest_sha256"], torch_version=str(torch.__version__),
                world_size=workers.world, microbatch=args.microbatch, accumulation=args.accumulation,
                global_batch=workers.world * args.accumulation * args.microbatch,
                trainer=trainer.config)


def write_table(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, stream.getvalue().encode())


def save(out, meta, state, trainer, workers):
    state_hash = workers.verify_state(trainer)
    streams = workers.gather(rng_state())
    if workers.rank == 0:
        path = out / "last.pt"
        write_checkpoint(path, dict(run_id=meta["run_id"], config=meta["config"], state=state,
                                   trainer=trainer.state_dict(), rank_rng=streams, state_hash=state_hash))
        dump(out / "last.json", dict(run_id=meta["run_id"], epoch=state["epoch"], offset=state["offset"],
                                    updates=trainer.training_updates, state_hash=state_hash, sha256=digest(path)))
    workers.barrier()


def restore(out, meta, trainer, workers):
    packet = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    if packet["run_id"] != meta["run_id"] or packet["config"] != meta["config"]:
        raise ValueError("Checkpoint does not belong to this RF-TE Cus500 job")
    trainer.load_state_dict(packet["trainer"])
    if workers.verify_state(trainer) != packet["state_hash"]:
        raise ValueError("Restored RF training state differs from checkpoint")
    state = packet["state"]
    completed = state["epoch"] - 1
    batch = meta["config"]["global_batch"]
    expected = completed * math.ceil(TRAIN_SIZE / batch) + state["offset"] // batch
    if (not 0 <= completed <= EPOCHS or len(state["history"]) != completed
            or not 0 <= state["offset"] < TRAIN_SIZE or state["offset"] % batch
            or sum(p["instances"] for p in state["partial"]) != state["offset"]
            or trainer.training_updates != expected or trainer.scheduler.last_epoch != completed
            or len(packet["rank_rng"]) != workers.world):
        raise ValueError("Invalid epoch, optimizer, scheduler or RNG cursor")
    set_rng(packet["rank_rng"][workers.rank])
    return state


def publish_validation(out, trainer, rows, epoch, run_id):
    # Re-entering after an interruption reuses only the report for these exact weights.
    checkpoint = out / "checkpoints" / f"epoch-{epoch:04}.pt"
    alias(out / "last.pt", checkpoint)
    sha = digest(checkpoint)
    dest = out / "validation" / f"{epoch:04}.json"
    if not dest.exists() or read(dest)["checkpoint_sha256"] != sha:
        if trainer.runner.amp:
            torch.cuda.empty_cache()
        result = validate(trainer.runner, rows)
        dump(dest, dict(**result, run_id=run_id, epoch=epoch, checkpoint_sha256=sha))
    history, curve = {}, []
    for e in VALIDATIONS:
        if e > epoch:
            break
        report = read(out / "validation" / f"{e:04}.json")
        if (report["run_id"] != run_id or report["epoch"] != e or report["val_count"] != 300
                or report["checkpoint_sha256"] != digest(out / "checkpoints" / f"epoch-{e:04}.pt")
                or [r["instance_id"] for r in report["rows"]] != [r["instance_id"] for r in rows]):
            raise ValueError(f"Wrong weights or validation coverage at epoch {e}")
        history[e] = report["rows"]
        curve.append({k: report[k] for k in ("epoch", "feasible", "val_count", "mean_km", "seconds", "checkpoint_sha256")})
    write_table(out / "val_curve.csv", curve)
    best = choose_best(history)
    alias(out / "checkpoints" / f"epoch-{best['epoch']:04}.pt", out / "best.pt")
    dump(out / "best.json", dict(**best, run_id=run_id, sha256=digest(out / "best.pt")))
    print(json.dumps(curve[-1]), flush=True)


def start_job(args, workers, trainer, data, stack):
    out = args.out
    config = configuration(args, workers, trainer, data)
    device = {"rank": workers.rank, "name": "cpu"}
    if not args.cpu:
        props = torch.cuda.get_device_properties(0)
        device.update(name=props.name, uuid=str(props.uuid))
    devices = workers.gather(device)
    if not args.cpu and len({d["uuid"] for d in devices}) != workers.world:
        raise RuntimeError("Two ranks use the same physical device")
    if workers.rank == 0:
        if args.mode == "fresh":
            if out.exists() and any(out.iterdir()):
                raise ValueError("Fresh training requires an empty output directory")
            # Publish a new job only after the initial restart point is complete.
            out.parent.mkdir(parents=True, exist_ok=True)
            out = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=out.parent, prefix=".rf-init-")))
            for folder in ("validation", "checkpoints"):
                (out / folder).mkdir()
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
            dump(out / "run.json", dict(run_id=f"rf-cvrp-cus500-{uuid.uuid4().hex}",
                                        commit=commit, devices=devices, config=config))
        lock = stack.enter_context((out / "worker.lock").open("r+" if args.mode == "resume" else "x"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    meta = workers.gather(read(out / "run.json") if workers.rank == 0 else None)[0]
    if meta["config"] != config:
        raise ValueError("Use the same Cus500 data, training settings and smoke mode for resume")
    if args.mode == "resume":
        state = restore(out, meta, trainer, workers)
    else:
        state = dict(epoch=1, offset=0, history=[], partial=[])
        save(out, meta, state, trainer, workers)
        if workers.rank == 0:
            os.rename(out, args.out)
            sync_directory(args.out.parent)
        workers.barrier()
    return meta, state


def finish_epoch(state, trainer, config):
    epoch = state["epoch"]
    parts = state["partial"]
    if (sum(p["instances"] for p in parts) != TRAIN_SIZE
            or len(parts) != math.ceil(TRAIN_SIZE / config["global_batch"])
            or trainer.training_updates != epoch * len(parts)):
        raise ValueError("Invalid RF epoch coverage or Adam count")
    def mean(key):
        return math.fsum(p[key] * p["instances"] for p in parts) / TRAIN_SIZE

    state["history"].append(dict(epoch=epoch, loss=mean("loss"), reward=mean("reward"),
                                 instances=TRAIN_SIZE, updates=len(parts), cumulative_updates=trainer.training_updates,
                                 learning_rate=trainer.runner.optimizer.param_groups[0]["lr"],
                                 amp_retries=sum(p["retries"] for p in parts)))
    trainer.end_epoch(epoch)
    state.update(epoch=epoch + 1, offset=0, partial=[])


def train(args, workers, trainer, data, meta, state):
    out, config = args.out, meta["config"]
    primary = workers.rank == 0
    while True:
        epoch = state["epoch"]
        if state["offset"] == 0 and epoch > 1:
            if primary:
                write_table(out / "train_curve.csv", state["history"])
                if epoch - 1 in VALIDATIONS and not args.smoke:
                    publish_validation(out, trainer, data["val"], epoch - 1, meta["run_id"])
            workers.barrier()
        if epoch > EPOCHS:
            if primary and not args.smoke:
                dump(out / "complete.json", dict(run_id=meta["run_id"], epochs=EPOCHS,
                     instances=TRAIN_SIZE * EPOCHS, updates=trainer.training_updates,
                     best=read(out / "best.json"), last_sha256=digest(out / "last.pt")))
            return

        order = permutation(TRAIN_SIZE, epoch)
        while state["offset"] < TRAIN_SIZE:
            offset = state["offset"]
            rows = [data["train"][i] for i in order[offset:offset + config["global_batch"]]]
            started = time.monotonic()
            metrics = workers.update(trainer, rows, epoch)
            state["partial"].append(metrics)
            state["offset"] += len(rows)
            status = dict(run_id=meta["run_id"], epoch=epoch, offset=state["offset"],
                          updates=trainer.training_updates, seconds=time.monotonic() - started, **metrics)
            end = state["offset"] == TRAIN_SIZE
            if end:
                finish_epoch(state, trainer, config)
            if end or args.smoke or trainer.training_updates % 10 == 0:
                save(out, meta, state, trainer, workers)
            if primary:
                dump(out / "status.json", status)
                print(json.dumps(status), flush=True)
            if args.smoke:
                if primary and args.mode == "resume":
                    dump(out / "smoke-validation.json", validate(trainer.runner, data["val"][:1]))
                workers.barrier()
                return
            if end:
                break


def run(args, rank, world):
    torch.set_num_threads(1)
    workers = Workers(rank, world, args.cpu)
    try:
        data = manifests(args.data)
        trainer = workers.trainer(args, data["train"])
        with ExitStack() as stack:
            meta, state = start_job(args, workers, trainer, data, stack)
            train(args, workers, trainer, data, meta, state)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

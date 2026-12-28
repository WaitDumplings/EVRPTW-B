"""Rank-zero publication and exact-cursor restart for RF-TE CVRP jobs."""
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
from .validation import check_coverage, choose_best, validate


EPOCHS = 1000
VALIDATIONS = tuple(range(50, EPOCHS + 1, 50))


def configuration(args, workers, trainer, data):
    return dict(job=f"rf-te-cvrp-cus{workers.customers}", initialization="scratch", seed=SEED,
                smoke=args.smoke, epochs=EPOCHS, validation_epochs=list(VALIDATIONS),
                train_count=len(data["train"]), val_count=len(data["val"]),
                revision=data["revision"], index_sha256=data["index_sha256"],
                manifest_sha256=data["manifest_sha256"], torch_version=str(torch.__version__),
                world_size=workers.world, microbatch=args.microbatch, accumulation=args.accumulation,
                global_batch=args.global_batch,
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
        raise ValueError("Checkpoint does not belong to this RF-TE CVRP job")
    trainer.load_state_dict(packet["trainer"])
    schedule = meta["config"]["trainer"]
    expected_lr = schedule["lr"]
    for milestone in schedule["scheduled_after_epochs"]:
        if milestone < packet["state"]["epoch"]:
            expected_lr *= schedule["gamma"]
    if (trainer.scheduler.base_lrs != [schedule["lr"]]
            or trainer.scheduler.get_last_lr() != [expected_lr]
            or trainer.runner.optimizer.param_groups[0]["lr"] != expected_lr):
        raise ValueError("Restored optimizer or scheduler does not match the planned LR")
    if workers.verify_state(trainer) != packet["state_hash"]:
        raise ValueError("Restored RF training state differs from checkpoint")
    state = packet["state"]
    train_size = meta["config"]["train_count"]
    completed = state["epoch"] - 1
    batch = meta["config"]["global_batch"]
    expected = completed * math.ceil(train_size / batch) + state["offset"] // batch
    if (not 0 <= completed <= EPOCHS or len(state["history"]) != completed
            or not 0 <= state["offset"] < train_size or state["offset"] % batch
            or sum(p["instances"] for p in state["partial"]) != state["offset"]
            or trainer.training_updates != expected or trainer.scheduler.last_epoch != completed
            or len(packet["rank_rng"]) != workers.world):
        raise ValueError("Invalid epoch, optimizer, scheduler or RNG cursor")
    set_rng(packet["rank_rng"][workers.rank])
    return state


def publish_validation(out, trainer, rows, epoch, run_id, workers):
    # Re-entering after an interruption reuses only the report for these exact weights.
    checkpoint = out / "checkpoints" / f"epoch-{epoch:04}.pt"
    dest = out / "validation" / f"{epoch:04}.json"
    needs_validation = False
    if workers.rank == 0:
        alias(out / "last.pt", checkpoint)
        sha = digest(checkpoint)
        needs_validation = not dest.exists() or read(dest)["checkpoint_sha256"] != sha
    # All ranks must take the same branch before entering the result collective.
    sharded = workers.customers == 1000
    if sharded:
        needs_validation = workers.gather(needs_validation)[0]
    if needs_validation:
        result = validate(trainer.runner, rows, workers if sharded else None)
    if workers.rank != 0:
        return
    if needs_validation:
        dump(dest, dict(**result, run_id=run_id, epoch=epoch, checkpoint_sha256=sha))
    history, curve = {}, []
    for e in VALIDATIONS:
        if e > epoch:
            break
        report = read(out / "validation" / f"{e:04}.json")
        if (report["run_id"] != run_id or report["epoch"] != e or report["val_count"] != 300
                or report["checkpoint_sha256"] != digest(out / "checkpoints" / f"epoch-{e:04}.pt")):
            raise ValueError(f"Wrong weights or validation coverage at epoch {e}")
        check_coverage(report["rows"], rows)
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
        device.update(name=props.name, uuid=str(props.uuid), pid=os.getpid(), total_mib=props.total_memory/2**20)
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
            dump(out / "run.json", dict(run_id=f"rf-cvrp-cus{workers.customers}-{uuid.uuid4().hex}",
                                        commit=commit, devices=devices, config=config))
        lock = stack.enter_context((out / "worker.lock").open("r+" if args.mode == "resume" else "x"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    meta = workers.gather(read(out / "run.json") if workers.rank == 0 else None)[0]
    if meta["config"] != config:
        raise ValueError("Use the same RF-TE data, training settings and smoke mode for resume")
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
    train_size = config["train_count"]
    epoch = state["epoch"]
    parts = state["partial"]
    if (sum(p["instances"] for p in parts) != train_size
            or len(parts) != math.ceil(train_size / config["global_batch"])
            or trainer.training_updates != epoch * len(parts)):
        raise ValueError("Invalid RF epoch coverage or Adam count")
    def mean(key):
        return math.fsum(p[key] * p["instances"] for p in parts) / train_size

    peaks = {f"rank{rank}_peak_{key}": max(p["memory"][rank][key] for p in parts)
             for rank, device in enumerate(parts[0]["memory"]) for key in device if key != "offloaded_mib"}
    state["history"].append(dict(epoch=epoch, loss=mean("loss"), reward=mean("reward"),
                                 instances=train_size, updates=len(parts), cumulative_updates=trainer.training_updates,
                                 learning_rate=trainer.runner.optimizer.param_groups[0]["lr"],
                                 amp_retries=sum(p["retries"] for p in parts),
                                 seconds=parts[-1]["epoch_seconds"], **peaks))
    trainer.end_epoch(epoch)
    state.update(epoch=epoch + 1, offset=0, partial=[])


def train(args, workers, trainer, data, meta, state):
    out, config = args.out, meta["config"]
    primary = workers.rank == 0
    train_size = config["train_count"]
    sharded_validation = workers.customers == 1000
    save_interval = 3 if sharded_validation else 10
    if args.pause_after is not None and (state["epoch"] > args.pause_after + 1
            or (state["epoch"] == args.pause_after + 1 and state["offset"])):
        raise ValueError("Checkpoint has already passed the requested validation boundary")
    while True:
        epoch = state["epoch"]
        if state["offset"] == 0 and epoch > 1:
            if primary:
                write_table(out / "train_curve.csv", state["history"])
            if epoch - 1 in VALIDATIONS and not args.smoke and (sharded_validation or primary):
                publish_validation(out, trainer, data["val"], epoch - 1, meta["run_id"], workers)
            if epoch - 1 == args.pause_after:
                if primary:
                    e = epoch - 1
                    (out / "pauses").mkdir(exist_ok=True)
                    dump(out / "pauses" / f"{e:04}.json", dict(
                        run_id=meta["run_id"], epoch=e, next_epoch=epoch, offset=0,
                        updates=trainer.training_updates, last_sha256=digest(out / "last.pt"),
                        best_sha256=digest(out / "best.pt"),
                        validation_sha256=digest(out / "validation" / f"{e:04}.json")))
                workers.barrier()
                return
            workers.barrier()
        if epoch > EPOCHS:
            if primary and not args.smoke:
                dump(out / "complete.json", dict(run_id=meta["run_id"], epochs=EPOCHS,
                     instances=train_size * EPOCHS, updates=trainer.training_updates,
                     best=read(out / "best.json"), last_sha256=digest(out / "last.pt")))
            return

        # Exclude validation and downtime, retain time spent on checkpointed steps.
        carried = state["partial"][-1]["epoch_seconds"] if state["partial"] else 0.
        epoch_start = time.monotonic()
        order = permutation(train_size, epoch)
        while state["offset"] < train_size:
            offset = state["offset"]
            rows = [data["train"][i] for i in order[offset:offset + config["global_batch"]]]
            started = time.monotonic()
            if not args.smoke and hasattr(trainer, "prefetch"):
                begin = offset + len(rows)
                following = [data["train"][i] for i in order[begin:begin + config["global_batch"]]]
                trainer.prefetch(following[workers.rank::workers.world])
            metrics = workers.update(trainer, rows, epoch)
            metrics["epoch_seconds"] = carried + time.monotonic() - epoch_start
            state["partial"].append(metrics)
            state["offset"] += len(rows)
            status = dict(run_id=meta["run_id"], epoch=epoch, offset=state["offset"],
                          updates=trainer.training_updates, seconds=time.monotonic() - started, **metrics)
            end = state["offset"] == train_size
            if end:
                finish_epoch(state, trainer, config)
            if end or args.smoke or trainer.training_updates % save_interval == 0:
                save(out, meta, state, trainer, workers)
            if primary:
                dump(out / "status.json", status)
                print(json.dumps(status), flush=True)
            if args.smoke:
                if args.mode == "resume" and (sharded_validation or primary):
                    subset = data["val"][:4 if sharded_validation else 1]
                    result = validate(trainer.runner, subset, workers if sharded_validation else None)
                    if primary:
                        dump(out / "smoke-validation.json", result)
                workers.barrier()
                return
            if end:
                break


def run(args, rank, world, *, worker_type):
    torch.set_num_threads(1)
    workers = worker_type(rank, world, args.cpu)
    try:
        data = manifests(args.data, customers=workers.customers)
        trainer = workers.trainer(args, data["train"])
        with ExitStack() as stack:
            if hasattr(trainer, "close"):
                stack.callback(trainer.close)
            meta, state = start_job(args, workers, trainer, data, stack)
            train(args, workers, trainer, data, meta, state)
    except Exception:
        # Report the failing rank before torchrun terminates peers in a collective.
        import traceback
        traceback.print_exc()
        raise
    else:
        if dist.is_initialized():
            dist.destroy_process_group()

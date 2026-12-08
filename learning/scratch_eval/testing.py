"""Evaluate the global selection using the native frozen decoder, then replay each candidate."""
import fcntl
from importlib import import_module, metadata
import os
from pathlib import Path
import platform

from .protocol import (OWNER, SPECS, atomic, budget, check, checkpoint_meta, expect, identity, read,
                       sha, test_manifests, valid_time)
from .selection import validate_gate

NATIVE_REJECTIONS = {"forced POMO start exceeds capacity", "native RF forced first starts include an infeasible customer",
                     "unserved customer cannot be served from depot"}


def evaluator(job, checkpoint, packet):
    spec = SPECS[job]
    if spec["family"] == "ev":
        from learning.cus100_test.ev import build
        return build(job, checkpoint, device="cuda", candidate_batch=spec["candidate_batch"])

    from learning.campaign.protocol import family
    from learning.cus100_test.cv import CVEvaluator

    class ScratchCV(CVEvaluator):
        def __init__(self):
            self.model, self.view = job.rsplit("-", 1)
            self.starts, self.augmentations = spec["starts"], spec["augmentations"]
            self.candidates = self.starts * self.augmentations
            check(self.candidates == spec["candidate_batch"], "inconsistent native search group")
            self.is_pr = self.model in ("pomo", "rf")
            adapter = import_module("learning.campaign." + family(job)).build(
                job, 1234, [], initialization="scratch", train_epochs=1000)
            self.runner = adapter.runner
            if self.is_pr:
                policy = adapter.policy
            else:
                adapter.decoder.forward = adapter.evaluation_forward
                policy = self.runner.policy
            policy.load_state_dict(packet["model_and_optimizer"]["policy"], strict=True)
            policy.eval()

    return ScratchCV()


def row_identity(job, gate, row, manifest_sha):
    spec = SPECS[job]
    ckpt = gate["checkpoints"][job]
    fields = {k:ckpt[k] for k in ("run_id","run_config_sha256","best_epoch","best_sha256",
                                    "initialization","release_sha","config_sha256")}
    return {**fields, **{k:row[k] for k in ("ordinal","split","seed","city","instance_id","sha256","solver_input_sha256","n")},
            "job":job, "method":spec["method"], "view":spec["view"], "host_role":OWNER[job],
            "weights_index_sha256":gate["checkpoints_sha256"], "manifest_sha256":manifest_sha,
            "search":budget(job,"test"), "expected_attempts":spec["attempts"], "instance_batch":1,
            "candidate_batch":spec["candidate_batch"]}


def verify_row(record, expected):
    from learning.cus100_test.protocol import check_record

    expect(record, expected, "test row")
    if record.get("native_rejection") is not None:
        check(expected["job"] in ("rf-cvrp","rf-vrptw","pomo-cvrp") and
              record["native_rejection"] in NATIVE_REJECTIONS and record["attempts"] == 0 and
              record["feasible"] is False, "unknown native rejection")
        # The source decoder rejected the input before it could produce any complete candidate.
        # Use the actual zero count to validate empty solution and timing, preserving the requested budget.
        check_record({**record, "expected_attempts":0}, {**expected, "expected_attempts":0})
    else:
        check_record(record, expected)
    check(type(record["attempts"]) is int and valid_time(record["inference_s"]) and valid_time(record["replay_s"]),
          "invalid attempts or inference time")
    if expected["view"] == "evrptw":
        expect(record, {"max_steps":444,"inference_batch":expected["candidate_batch"]}, "native EV decode")
        if record["feasible"]:
            check(type(record["charging_stops"]) is int and record["charging_stops"] >= 0, "missing charging count")
    else:
        check(record["charging_stops"] is None, "unexpected EV stops")
    check(isinstance(record["gpu_name"], str) and record["gpu_name"].strip() and
          isinstance(record["gpu_uuid"], str) and record["gpu_uuid"].startswith("GPU-"), "missing GPU identity")


def worker(args):
    import torch
    from learning.campaign.worker import seed_all

    common = identity()
    gate = validate_gate(read(args.gate), common)
    job = args.job
    spec = SPECS[job]
    check(job in OWNER and OWNER[job] == args.host, "foreign host assignment")
    check(torch.cuda.device_count() == 1, "one visible GPU is required")
    props = torch.cuda.get_device_properties(0)
    uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
    check(uuid.lower() == os.environ["CUDA_VISIBLE_DEVICES"].lower(), "wrong physical GPU")
    check(torch.__version__ == ("2.5.1+cu121" if spec["runtime"] == "maojie" else "2.7.0+cu126"), "wrong PyTorch")
    if spec["runtime"] in ("rf","road"):
        check(metadata.version("rl4co") == ("0.7.0" if spec["runtime"] == "rf" else "0.6.0"), "wrong RL4CO")
    ckpt = gate["checkpoints"][job]
    file = args.jobs_root / job / "best.pt"
    check(sha(file) == ckpt["best_sha256"], "best weights differ from global selected index")
    packet = torch.load(file, map_location="cpu", weights_only=False)
    meta = checkpoint_meta(packet, job, common)
    expect(meta, dict(run_id=ckpt["run_id"], epoch=ckpt["best_epoch"], run_config_sha256=ckpt["run_config_sha256"]),
           "selected checkpoint provenance")
    seed_all(1234)
    torch.set_num_threads(1)
    model = evaluator(job, file, packet)
    del packet
    hardware = dict(gpu_name=props.name, gpu_uuid=uuid, gpu_index=args.gpu, host=platform.node(),
                    torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
    for split, (rows, msha) in test_manifests(args.data_root).items():
        folder = args.out / "records" / job / split
        folder.mkdir(exist_ok=True, parents=True)
        with (folder/".worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reused = 0
            for i,row in enumerate(rows):
                path = args.data_root / row["relative_path"]
                check(sha(path) == row["sha256"], f"changed {split} instance {path}")
                key = row_identity(job, gate, row, msha)
                dest = folder / (row["instance_id"] + ".json")
                if dest.exists():
                    try:
                        verify_row(read(dest), key)
                    except (ValueError, OSError, KeyError, TypeError):
                        pass
                    else:
                        reused += 1
                        continue
                result = model.evaluate({**row, "path":str(path)}, row["seed"])
                record = {**result, **key, **hardware}
                verify_row(record, key)
                atomic(dest, record)
                if (i + 1) % 50 == 0:
                    print(f"{job} {split} {i+1}/500", flush=True)
            print(f"COMPLETE {job} {split} 500 reused={reused}", flush=True)

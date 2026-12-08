"""Evaluate one policy with one visible CUDA device and persist one completed record per instance."""
import argparse
import fcntl
import importlib
import json
import os
from pathlib import Path
import importlib.metadata
import time

import numpy as np
import torch

from protocol import FREEZE, atomic, check_record, read, sha

def run(args):
    config = read(FREEZE / "config.json")
    spec = config["jobs"][args.job]
    weights = read(FREEZE / "weights.json")
    checkpoint = args.weights_root / weights[args.job]["file"]
    if sha(checkpoint) != weights[args.job]["sha256"]:
        raise ValueError("best checkpoint hash mismatch")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("worker requires exactly one visible GPU")
    expected_torch = "2.5.1+cu121" if spec["runtime"] == "maojie" else "2.7.0+cu126"
    if str(torch.__version__) != expected_torch:
        raise RuntimeError(f"expected {expected_torch}, loaded {torch.__version__}")
    if spec["runtime"] in ("rf","road"):
        expected_rl4co = "0.7.0" if spec["runtime"] == "rf" else "0.6.0"
        if importlib.metadata.version("rl4co") != expected_rl4co:
            raise RuntimeError(f"wrong RL4CO overlay; expected {expected_rl4co}")
    props = torch.cuda.get_device_properties(0)
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    actual = "GPU-" + str(props.uuid).removeprefix("GPU-")
    if actual.lower() != visible.lower():
        raise RuntimeError("GPU UUID differs from reservation")
    from learning.campaign.protocol import ROOT as historic
    if historic.resolve() != Path(os.environ["EVB_HISTORICAL_SOURCE"]).resolve():
        raise RuntimeError("wrong historical adapter import")
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    np.random.seed(1234)
    evaluator = importlib.import_module(spec["family"]).build(args.job, checkpoint, device="cuda", candidate_batch=spec["candidate_batch"])
    base = dict(job=args.job, method=spec["method"], view=spec["view"], n=100, release_sha=args.release_sha,
                adapter_revision=spec["revision"], config_sha256=sha(FREEZE / "config.json"),
                weights_index_sha256=sha(FREEZE / "weights.json"), weight_sha256=weights[args.job]["sha256"],
                instance_batch=1, candidate_batch=spec["candidate_batch"], expected_attempts=spec["attempts"])
    hardware = dict(gpu_name=props.name, gpu_uuid=visible, gpu_index=args.gpu, torch_version=str(torch.__version__),
                    cuda_version=torch.version.cuda, host=os.uname().nodename, host_role=args.host)
    for split in args.splits:
        manifest = FREEZE / f"instances-{split}.json"
        entries = read(manifest)["rows"]
        folder = args.out / "records" / args.job / split
        folder.mkdir(parents=True, exist_ok=True)
        split_meta = dict(**base, split=split, manifest_sha256=sha(manifest))
        with (folder / ".worker.lock").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reused = 0
            for pos, item in enumerate(entries):
                path = args.data_root / item["relative_path"]
                if sha(path) != item["sha256"]:
                    raise ValueError(f"input hash mismatch {path}")
                identity = {**split_meta, **{k:item[k] for k in ("instance_id","ordinal","seed","sha256","solver_input_sha256","city")}}
                if pos != item["ordinal"] or item["seed"] != config["seed_base"]+pos or item["n"]!=100 or item["split"]!=split:
                    raise ValueError("manifest order/seed mismatch")
                target = folder / (item["instance_id"]+".json")
                if target.exists():
                    try:
                        prior = read(target)
                        check_record(prior, identity)
                    except (KeyError, TypeError, ValueError, OSError):
                        print(f"Replacing mismatched or incomplete record {target}", flush=True)
                    else:
                        reused += 1
                        continue
                result = evaluator.evaluate({**item, "path":str(path)}, item["seed"])
                data = {**result, **identity, **hardware}
                check_record(data, identity)
                atomic(target,data)
                if (pos+1)%25 == 0 or pos==0:
                    print(f"{args.job} {split} {pos+1}/{len(entries)} reused={reused} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}",flush=True)
            print(f"COMPLETE {args.job} {split} {len(entries)} reused={reused}",flush=True)

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    for name in ("out","data-root","weights-root"):
        ap.add_argument("--"+name,type=Path,required=True)
    for name in ("job","release-sha","host","gpu"):
        ap.add_argument("--"+name,required=True)
    ap.add_argument("--splits",nargs="+",required=True,choices=["test1","test2"])
    run(ap.parse_args())

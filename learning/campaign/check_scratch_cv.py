"""Exercise a full, single-view scratch Adam update from a checkpoint-free native source tree."""
import argparse
from collections import Counter
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

from adapters.paths import DEPS
from learning.campaign.protocol import ROOT, SEED, SIZES, family, permutation, rows
from learning.campaign.worker import seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=[j for j in SIZES if not j.endswith("-evrptw")])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT/"releases/cus100-test-v1/training/cus100-manifest.json.gz")
    args = parser.parse_args()
    suffixes = (".pt", ".pth", ".ckpt", ".safetensors", ".onnx")
    weights = [str(p) for p in DEPS.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
    if weights:
        raise RuntimeError(f"scratch native source tree contains weight files: {weights}")
    def audit(event, data):
        if event == "open" and isinstance(data[0], (str,bytes)) and os.fsdecode(data[0]).lower().endswith(suffixes):
            raise RuntimeError(f"a scratch update tried to read weights: {data[0]}")
    sys.addaudithook(audit)
    with (gzip.open(args.manifest,"rt") if args.manifest.suffix == ".gz" else args.manifest.open()) as f:
        manifest = json.load(f)
    train = rows("train", manifest)
    assert len(train) == 10_000 and len(set(r["instance_id"] for r in train)) == len(train)
    seed_all(SEED)
    torch.set_num_threads(1)
    mod = importlib.import_module("learning.campaign."+family(args.job))
    model = mod.build(args.job, SEED, train, initialization="scratch", train_epochs=1000)
    runner = model.runner
    policy = runner.model if args.job=="pomo-cvrp" else runner.policy
    optimizer = runner.optimizer
    def model_hash():
        h = hashlib.sha256()
        for name,tensor in policy.state_dict().items():
            h.update(name.encode()); h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before = model_hash()
    assert model.config["initialization"]=="scratch" and model.config["author_checkpoint"] is None
    assert not optimizer.state and type(optimizer).__name__=="Adam"
    n=math.prod(SIZES[args.job])
    batch=[train[i] for i in permutation(len(train),1)[:n]]
    torch.cuda.synchronize()
    t=time.perf_counter()
    result=model.update(batch,1,0)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    after=model_hash()
    counters=Counter(int(v["step"]) for v in optimizer.state.values() if "step" in v)
    assert before!=after and set(counters)=={1} and result["optimizer_steps"]==1
    assert result["instance_ids"]==[r["instance_id"] for r in batch] and result["trajectories"]==n*model.starts
    assert all(math.isfinite(result[k]) for k in ("loss","reward","grad_norm","parameter_delta","learning_rate"))
    assert result["grad_norm"]>0 and result["parameter_delta"]>0 and result["reward"]<0
    assert math.isclose(result["loss"], sum(result["loss_components"].values()), abs_tol=1e-5, rel_tol=1e-5)
    output=dict(job=args.job, seed=SEED, gpu=torch.cuda.get_device_name(), gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                dependencies=str(DEPS), forbidden_weight_files=weights, weight_file_open_guard="active",
                init_sha256=before, after_one_adam_step_sha256=after, adam_step_counters=dict(counters),
                config=model.config, update_seconds=elapsed, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                **{k:v for k,v in result.items() if k not in ("update_seconds", "peak_allocated_mib")})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(output,allow_nan=False,indent=2)+"\n")
    print(args.job,len(batch),result["loss"],result["reward"],counters,flush=True)


if __name__=="__main__":
    main()

"""Smoke the actual full Cus100 effective batch under deterministic CUDA kernels."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from learning.campaign.pr import build
from learning.campaign.protocol import rows as load_rows
from runtime import write_json

def main(job):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1234)
    base=ROOT/"outputs/campaign-v1"
    manifest=json.loads((base/"cus100-manifest.json").read_text())
    train=load_rows("train",manifest)
    model=build(job,1234,train)
    b=model.microbatch*model.accumulation
    ref=next(r for r in csv.DictReader((ROOT/"outputs/cus100-2080ti/pr/summary.csv").open()) if f"{r['model']}-{r['view']}"==job)
    out=dict(job=job,cus100_disposable_preflight=True,full_100_starts=True,optimizer="Adam",
             code="learning/campaign/pr_preflight.py",deterministic=torch.are_deterministic_algorithms_enabled(),
             cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],prior_short_update_s=float(ref["update_s"]),
             prior_peak_reserved_mib=float(ref["peak_reserved_mib"]),prior_microbatch=int(ref["microbatch"]),
             prior_accumulation=int(ref["accumulation"]),config=model.config,updates=[])
    path=base/f"provenance/formal-preflight-{job}.json"
    with torch.no_grad():
        validate=model.validate(load_rows("val",manifest)[0],5678)
        if not validate["feasible"]:raise ValueError("validation failed")
        out["validation"]=validate
    for step in range(2):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        r=model.update(train[step*b:(step+1)*b],1,step)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        r.update(seconds=seconds,instances_s=b/seconds,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                 peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,warmup=step==0)
        out["updates"].append(r)
        write_json(path,out)
    out["status"]="complete"
    write_json(path,out)
    print(job,"ok",out["updates"][-1]["seconds"],out["updates"][-1]["peak_reserved_mib"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("job");main(p.parse_args().job)

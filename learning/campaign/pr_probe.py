"""Profile a fixed Cus500 training manifest using native POMO/RF policies."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import shlex
import sys
import time
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from learning.campaign.pr import Trainer
from runtime import file_hash, write_json


def profile(job,manifest_path,out):
    group=json.loads(manifest_path.read_text())["train"]
    if len({r["city"] for r in group[:10]})!=10 or len({r["instance_id"] for r in group})!=len(group):
        raise ValueError("probe requires 10-city ordered public manifest")
    if torch.cuda.device_count()!=1 or "2080 Ti" not in torch.cuda.get_device_name():
        raise ValueError("expected one 2080 Ti")
    torch.set_num_threads(1)
    seed=1234
    doc=dict(job=job,scale="Cus500",seed=seed,manifest_sha256=file_hash(manifest_path),
             active_gpu=os.environ["CUDA_VISIBLE_DEVICES"],device=torch.cuda.get_device_name(),
             torch=torch.__version__,cuda=torch.version.cuda,
             command=shlex.join([sys.executable,*sys.argv]),inference=[],training=[])
    out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        write_json(out,doc)
    def model(starts):
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(seed)
        x=Trainer(job,seed,group,customers=500,starts=starts)
        doc.update(author_sha256=x.config["model_sha256"],author_checkpoint=x.config["author_checkpoint"])
        return x
    def measure(x, call):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before=time.perf_counter()
        orig=torch.autograd.backward
        def back(*args,**kw):
            x.stage("backward")
            return orig(*args,**kw)
        try:
            with patch.object(torch.autograd,"backward",back):
                result=call()
            torch.cuda.synchronize()
            result.update(status="ok")
        except (RuntimeError,ValueError,FloatingPointError) as error:
            result=dict(status="failed",error=f"{type(error).__name__}: {error}",stage=x.current_stage,
                        oom=isinstance(error,torch.OutOfMemoryError) or "out of memory" in str(error).lower())
        result.update(seconds=time.perf_counter()-before,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        return result
    for starts in (500,100,32):
        x=model(starts)
        samples=[]
        doc["inference"].append(dict(starts=starts,augmentation=8,mode="author greedy multi-start",cases=samples))
        for i,r in enumerate(group[:10]):
            torch.manual_seed(5678+i)
            res=measure(x,lambda:x.validate(r,5678+i))
            res.update(city=r["city"],instance_id=r["instance_id"])
            samples.append(res)
            save()
            if res["status"]=="failed":
                break
        del x
        if all(r["status"]=="ok" for r in samples) or not samples[-1].get("oom"):
            break
    for starts in (500,100,32):
        b1ok=False
        best_speed=0.
        for b in (1,2,4,8,16,32):
            x=model(starts)
            x.microbatch=b
            x.accumulation=1
            rec=dict(starts=starts,microbatch=b,accumulation=1,effective_batch=b,updates=[])
            doc["training"].append(rec)
            for j in range(3):
                batch=[group[t%len(group)] for t in range(j*b,(j+1)*b)]
                res=measure(x,lambda:x.update(batch,1,j))
                res["instance_ids"]=[v["instance_id"] for v in batch]
                res["warmup"]=j==0
                rec["updates"].append(res)
                if res["status"]=="failed":
                    break
            del x
            ok=len(rec["updates"])==3 and rec["updates"][-1]["status"]=="ok"
            rec["status"]="ok" if ok else "failed"
            if ok:
                timed=rec["updates"][1:]
                sec=sum(r["seconds"] for r in timed)
                rec.update(update_s=sec/len(timed),instances_s=len(timed)*b/sec,
                           peak_allocated_mib=max(r["peak_allocated_mib"] for r in rec["updates"]),
                           peak_reserved_mib=max(r["peak_reserved_mib"] for r in rec["updates"]))
                if b==1:
                    b1ok=True
            save()
            if not ok or rec["peak_reserved_mib"]>8500 or (b>=4 and rec["instances_s"]<best_speed*1.08):
                break
            best_speed=max(best_speed,rec["instances_s"])
        if b1ok or not rec["updates"][-1].get("oom"):
            break
    good=[r for r in doc["training"] if r["status"]=="ok"]
    if good:
        normal=max(r["starts"] for r in good)
        same=[r for r in good if r["starts"]==normal]
        safe=[r for r in same if r["peak_reserved_mib"]<=9000] or same
        max_speed=max(r["instances_s"] for r in safe)
        rec=min((r for r in safe if r["instances_s"]>=max_speed*.9),key=lambda r:r["microbatch"])
        doc["recommended"]={k:rec[k] for k in ("starts","microbatch","accumulation","effective_batch","update_s","instances_s","peak_allocated_mib","peak_reserved_mib")}
        doc["recommended"]["native_starts"]=normal==500
    else:
        doc["recommended"]=None
    doc["status"]="complete"
    save()
    print(job,doc["recommended"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("job",choices=["pomo-cvrp","rf-cvrp","rf-vrptw"])
    parser.add_argument("--manifest",type=Path,default=ROOT/"outputs/campaign-v1/cus500-manifest.json")
    args=parser.parse_args()
    profile(args.job,args.manifest,ROOT/f"outputs/campaign-v1/cus500/pr/{args.job}.json")

"""Check a complete optimizer checkpoint across two independent author model constructions."""
import argparse
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from learning.campaign.road import Adapter,reproducible_cuda

def state():
    return torch.random.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state()

def restore(r):
    torch.random.set_rng_state(r[0]);torch.cuda.set_rng_state(r[1]);random.setstate(r[2]);np.random.set_state(r[3])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job")
    p.add_argument("--size",type=int,choices=(100,500),default=500)
    p.add_argument("--deterministic",action="store_true")
    a=p.parse_args()
    if a.deterministic:
        reproducible_cuda()
    model,view=a.job.rsplit("-",1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("medium")
    random.seed(1234);np.random.seed(1234);torch.manual_seed(1234)
    train=json.loads((ROOT/f"outputs/campaign-v1/cus{a.size}-manifest.json").read_text())["train"]
    make=lambda:Adapter(model,view,a.size,starts=8 if a.size==500 else None,batch=2 if a.size==500 else None)
    n=2 if a.size==500 else 64
    tail=1 if a.size==500 else 16
    trainer=make()
    initial=trainer.update(train[:n],1,0)
    trainer.end_epoch(1)
    snapshot=io.BytesIO()
    torch.save(trainer.state_dict(),snapshot)
    rng=state()
    first=trainer.update(train[n:n+tail],2,1)
    vals={k:v.detach().cpu().clone() for k,v in trainer.runner.policy.state_dict().items()}
    del trainer
    torch.cuda.empty_cache()
    resumed=make()
    snapshot.seek(0)
    resumed.load_state_dict(torch.load(snapshot,map_location="cpu",weights_only=False))
    restore(rng)
    second=resumed.update(train[n:n+tail],2,1)
    diff=max((x-v.detach().cpu()).abs().max().item() for (k,x),v in zip(vals.items(),resumed.runner.policy.state_dict().values()) if x.is_floating_point())
    comparable=(first["instance_ids"]==second["instance_ids"] and first["grad_norm"]==second["grad_norm"] and first["loss"]==second["loss"] and diff==0)
    result=dict(job=a.job,size=a.size,deterministic=a.deterministic,first_update_source_instances=n,tail_source_instances=tail,checkpoint_bytes=len(snapshot.getbuffer()),resume_parameters_max_abs=diff,
                first={k:first[k] for k in ("instance_ids","grad_norm","loss","learning_rate","effective_batch")},
                resumed={k:second[k] for k in ("instance_ids","grad_norm","loss","learning_rate","effective_batch")},
                precision=resumed.config["precision"],exact_reproduction=comparable,
                timed_tail_s=first.get("update_seconds"),resumed_timed_tail_s=second.get("update_seconds"),
                full_batch_initial_s=initial.get("update_seconds"),
                peak_reserved_full_mib=initial["peak_reserved_mib"])
    if a.deterministic:
        # Same checkpoint, batch, starts and RNG, changing only CUDA reduction mode.
        # This extra diagnostic does not advance the formal campaign.
        torch.use_deterministic_algorithms(False)
        snapshot.seek(0)
        resumed.load_state_dict(torch.load(snapshot,map_location="cpu",weights_only=False))
        restore(rng)
        default=resumed.update(train[n:n+tail],2,1)
        result["same_tail_default_reduction_s"]=default["update_seconds"]
        result["default_grad_norm"]=default["grad_norm"]
        result["default_loss"]=default["loss"]
    parent=ROOT/("outputs/campaign-v1/cus500/road" if a.size==500 else "outputs/campaign-v1/provenance/road-resume")
    parent.mkdir(parents=True,exist_ok=True)
    path=parent/(a.job+("-deterministic" if a.deterministic else "")+"-resume.json")
    path.write_text(json.dumps(result,indent=2)+"\n")
    if not comparable:
        raise ValueError("native restart check was not bitwise reproducible")
if __name__=="__main__":
    main()

"""One isolated GPU Cus500 probe; each JSON is safe to retain on OOM."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from learning.campaign.ev import EVTrainer


def execute(name, phase, batch, starts, run):
    manifest=json.loads((run/"cus500-manifest.json").read_text())
    rows=manifest["train"]
    out=run/"cus500/ev"/f"{name}-{phase}-b{batch}-s{starts}.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    doc=dict(model=name,view="evrptw",phase=phase,microbatch=batch,starts=starts,accumulation=1,
             seed=1234,receipt_version=1,command=sys.argv,updates=[],status="running")
    def save():
        tmp=out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+"\n");tmp.replace(out)
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==1 and "2080 Ti" in torch.cuda.get_device_name(0)
    trainer=None
    try:
        trainer=EVTrainer(name+"-evrptw",1234,rows,starts=starts)
        trainer.report_routes=True
        if name=="lin" and phase=="train":
            # Measure frozen rollout baseline. A fresh EMA with B=1 centers its first observation to an identically zero advantage.
            trainer.args.ema_warmup_steps=0
            trainer.config["trainer_config"]["ema_warmup_steps"]=0
        doc.update(config=trainer.config,device=torch.cuda.get_device_name(0),torch_version=torch.__version__,cuda=torch.version.cuda)
        if phase=="infer":
            groups=[(10,True)]+[(i,False) for i in range(10)]
            for i,warm in groups:
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                result=trainer.validate(rows[i],5678+i)
                torch.cuda.synchronize()
                doc["updates"].append(dict(warmup=warm,seconds=time.perf_counter()-start,instances=1,
                    allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    **result))
                save()
        else:
            phases=[(1,"soft"),(51,"hard")] if name=="chen" else [(1,"ppo" if name=="terran" else "frozen")]
            if phase in ("hard","soft"):
                phases=[(ep,st) for ep,st in phases if st==phase]
            step=0
            for epoch,stage in phases:
                for i in range(3):
                    doc["active_stage"]=stage
                    doc["active_cycle"]=i
                    batch_rows=[rows[j%len(rows)] for j in range(step*batch,(step+1)*batch)]
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                    result=trainer.update(batch_rows,epoch,step)
                    torch.cuda.synchronize()
                    doc["updates"].append(dict(warmup=i==0,seconds=time.perf_counter()-start,instances=batch,stage=stage,
                        allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                        **result))
                    save()
                    step+=1
        doc["status"]="ok"
    except Exception as error:
        try:
            torch.cuda.synchronize()
        except RuntimeError:
            pass
        doc.update(status="oom" if isinstance(error,torch.OutOfMemoryError) or "out of memory" in str(error).lower() else "failed",
                   failure_location=trainer.stage if trainer else "initialization", error=str(error),traceback=traceback.format_exc(),
                   failure_allocated_mib=torch.cuda.max_memory_allocated()/2**20,failure_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save()
    print(out,doc["status"],doc.get("failure_location"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=["lin","chen","terran"])
    p.add_argument("phase",choices=["train","infer","soft","hard"])
    p.add_argument("batch",type=int)
    p.add_argument("starts",type=int)
    p.add_argument("--run",type=Path,default=ROOT/"outputs/campaign-v1")
    a=p.parse_args()
    execute(a.name,a.phase,a.batch,a.starts,a.run)

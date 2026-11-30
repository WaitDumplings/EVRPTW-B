"""Single-point Cus500 GPU short measurement, or orchestrate an adaptive ladder for one job."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/campaign-v1/cus500/road"
MANIFEST=ROOT/"outputs/campaign-v1/cus500-manifest.json"
N=500
sys.path.insert(0,str(ROOT))


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(".tmp")
    pending.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    pending.replace(path)

def serial_validate(adapter,row,seed):
    """Retain all eight author augmentations/starts, execute one symmetry at a time."""
    import torch
    from tensordict import TensorDict
    from rl4co.utils.ops import unbatchify
    from learning.resources import road as measured
    runner=adapter.runner
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    task=measured.load_view(Path(row["path"]),adapter.view)
    fields=measured.prepare(task,adapter.model,adapter.view)
    td=TensorDict(fields,batch_size=[1])
    state=runner.augment(runner.env.reset(td))
    read_s=time.perf_counter()-start
    adapter.decoder.forward=adapter.evaluation_forward
    runner.policy.eval()
    candidates=[]
    costs=[]
    start=time.perf_counter()
    for i in range(8):
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
            out=runner.policy(state[i:i+1].cuda(),runner.env,return_actions=True,phase="val",calc_reward=True,num_starts=adapter.starts)
        candidates.append(unbatchify(out['actions'],adapter.starts).cpu())
        costs.append(-unbatchify(out['reward'],adapter.starts).cpu())
    torch.cuda.synchronize()
    sec=time.perf_counter()-start
    maxlen=max(c.shape[-1] for c in candidates)
    actions=torch.cat([torch.nn.functional.pad(c,(0,maxlen-c.shape[-1])) for c in candidates],dim=1)
    costs=torch.cat(costs,dim=1)
    start=time.perf_counter()
    d=measured.audit([task],[row],actions,costs,True)[0]
    best=d["selected"]
    return dict(instance_id=d["instance_id"],feasible=best is not None,distance_m=best["distance_m"] if best else None,
                routes=best["routes"] if best else [],reason=None if best else d["first_failure"],
                candidates=d["candidate_count"],feasible_candidates=d["feasible_candidates"],starts=adapter.starts,
                native_winner_feasible=d["native_winner_feasible"],native_winner_m=d["native_winner_m"],
                first_invalid_candidate_reason=d["first_failure"],
                augmentations=8,simultaneous_augmentations=1,raw_reward_max_error_m=d["max_reward_error_m"],
                sha256=d["sha256"],source_matrix_sha256=d["source_matrix_sha256"],read_s=read_s,
                decode_s=sec,replay_s=time.perf_counter()-start,**measured.memory())


def point(args):
    import torch
    from learning.campaign.road import Adapter, measured
    from runtime import file_hash
    model,view=args.job.rsplit("-",1)
    rows=json.loads(MANIFEST.read_text())["train"]
    if len({r["instance_id"] for r in rows})!=len(rows) or len(set(r["city"] for r in rows))!=10:
        raise ValueError("shared ten-city manifest has duplicate IDs or missing cities")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("medium")
    torch.manual_seed(1234)
    report=dict(job=args.job,mode=args.mode,starts=args.starts,microbatch=args.batch,accumulation=1,
                amp_scale=args.amp_scale,fp32_train=args.fp32_train,native_starts=500+int(model!="matnet-radar" and view=="cvrp"),seed=1234,
                manifest_sha256=file_hash(MANIFEST),checkpoint_sha256=file_hash(measured.checkpoint(model,view)),
                cuda_device=os.environ["CUDA_VISIBLE_DEVICES"],pytorch=str(torch.__version__),
                cuda=torch.version.cuda,command=shlex.join([sys.executable,*sys.argv]),updates=[])
    adapter=None
    try:
        if torch.cuda.device_count()!=1 or "2080 Ti" not in torch.cuda.get_device_name(0):
            raise RuntimeError("requires reserved single RTX 2080 Ti")
        start=time.perf_counter()
        adapter=Adapter(model,view,N,args.starts,args.batch,args.amp_scale,args.fp32_train)
        torch.cuda.synchronize()
        report["load_s"]=time.perf_counter()-start
        if args.mode in ("infer","infer-serial"):
            start=time.perf_counter()
            result=(serial_validate(adapter,rows[0],5678) if args.mode=="infer-serial" else adapter.validate(rows[0],5678))
            report.update(result=result,wall_s=time.perf_counter()-start)
        else:
            # Warm one complete update and time two further updates on distinct release instances.
            for i in range(3):
                group=rows[i*args.batch:(i+1)*args.batch]
                if len(group)!=args.batch:
                    raise ValueError("short training manifest")
                start=time.perf_counter()
                result=adapter.update(group,epoch=1,step=i)
                result.update(warmup=i==0,wall_s=time.perf_counter()-start)
                report["updates"].append(result)
                write(args.out,report)
        report["status"]="ok"
    except (RuntimeError,ValueError,AssertionError,MemoryError) as exc:
        stack=traceback.format_exc()
        stage="initialization" if adapter is None else adapter.stage
        if "loss_mean.backward()" in stack or ".backward()" in stack:
            stage="backward"
        elif "pre_decoder_hook" in stack or "post_decoder_hook" in stack:
            stage="decoding"
        report.update(status="failed",stage=stage,error=str(exc),traceback=stack,
                      oom=isinstance(exc,torch.OutOfMemoryError) or "out of memory" in str(exc).lower(),
                      failure_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      failure_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write(args.out,report)
    return report

def orchestrate(job):
    model,view=job.rsplit("-",1)
    native=N+int(model!="matnet-radar" and view=="cvrp")
    env_root=ROOT.parent/"cus100-resource-env"
    script=Path(__file__).resolve()
    rows=[]
    def run(mode,s,b):
        p=OUT/f"{job}-{mode}-s{s}-b{b}.json"
        if not p.exists() or json.loads(p.read_text()).get("status") not in ("ok","failed"):
            cmd=["bash",str(ROOT/"learning/resources/gpu.sh"),"env",f"PYTHONPATH={env_root}/road-packages:{env_root}/native-gpu27-deps",str(env_root/"native-gpu27/bin/python"),str(script),
                 job,"--mode",mode,"--starts",str(s),"--batch",str(b),"--out",str(p)]
            with p.with_suffix(".log").open("w") as log:
                proc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if proc.returncode or not p.exists():
                raise RuntimeError(f"probe child failed; inspect {p.with_suffix('.log')}")
        r=json.loads(p.read_text())
        rows.append(p.name)
        return r
    successful={}
    for mode in ("infer","train"):
        for starts in (native,100,32,8):
            first=run(mode,starts,1)
            if first["status"]=="ok":
                successful[mode]=starts
                break
            if not first.get("oom") and not any(x in first.get("error","") for x in ("non-finite","nonfinite")):
                break
    if "train" in successful:
        s=successful["train"]
        prev=None
        for b in (1,2,4,8,16):
            r=next((json.loads((OUT/f).read_text()) for f in rows if f==f"{job}-train-s{s}-b{b}.json"),None) or run("train",s,b)
            if r["status"]!="ok":
                break
            timed=[u for u in r["updates"] if not u["warmup"]]
            rate=b*len(timed)/sum(u["wall_s"] for u in timed)
            if max(u["peak_reserved_mib"] for u in r["updates"])>7500 or (prev and rate<prev*1.12):
                break
            prev=rate
    write(OUT/f"{job}-ladder.json",dict(job=job,completed=True,rows=rows,healthy_starts=successful))
    print(job,successful,rows,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job")
    p.add_argument("--mode",choices=["infer","infer-serial","train"])
    p.add_argument("--starts",type=int)
    p.add_argument("--batch",type=int)
    p.add_argument("--out",type=Path)
    p.add_argument("--amp-scale",type=float,default=.5)
    p.add_argument("--fp32-train",action="store_true")
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mode:
        point(args)
    else:
        orchestrate(args.job)

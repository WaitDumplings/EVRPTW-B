"""Run three independent GPU workers, persist job allocation, and produce milestone reports."""
import contextlib
import csv
import datetime
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from collections import Counter

from .protocol import OUT,ROOT,GPU,SIZES,SEED,VAL_SEED,dump,read,epochs,validations,atomic,family,digest

EV={"A":"terran-evrptw","B":"lin-evrptw","C":"chen-evrptw"}
QUEUE=["rrnco-vrptw","rrnco-radar-vrptw","rrnco-cvrp","pomo-cvrp","matnet-radar-cvrp","rrnco-radar-cvrp","rf-vrptw","rf-cvrp"]
PY=Path("/home/npg/miniconda3/envs/maojie/bin/python")
def interpreter(job):
    res=ROOT.parent/"cus100-resource-env"
    env=os.environ.copy()
    env.update(PYTHONHASHSEED=str(SEED),EVRPTWD_READER=str(ROOT/".deps/learning/EVRPTW-D-HF"),PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    if family(job) in ("pr","road"):
        env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    if family(job)=="road" or job.startswith("rf-"):
        paths=[res/"road-packages" if family(job)=="road" else ROOT/".deps/learning/routefinder",res/"native-gpu27-deps",ROOT]
        env["PYTHONPATH"]=os.pathsep.join(map(str,paths))
        return res/"native-gpu27/bin/python",env
    env["PYTHONPATH"]=str(ROOT)
    return PY,env

def gpu_busy(gpu):
    out=subprocess.check_output(["nvidia-smi","-i",gpu,"--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    return bool(out.strip())

def identity(pid):
    try:
        fields=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return fields[19] if fields[0]!="Z" else None
    except (OSError,IndexError):
        return None

def job_locked(job):
    path=OUT/"jobs"/job/"worker.lock"
    if not path.exists():
        return False
    with path.open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False

def ready(job, attempts, commit):
    folder=OUT/"jobs"/job
    if (folder/"complete.json").exists(): return False
    if not attempts: return True
    a=attempts[-1]
    if a.get("returncode") is None: return True   # Restart after supervisor or machine interruption
    if a["commit"]!=commit: return True
    retry=folder/"retry"
    if retry.exists() and retry.stat().st_mtime>a.get("ended",0): return True
    if len([x for x in attempts if x["commit"]==commit and x.get("returncode") is not None])<2:
        return time.time()-a["ended"]>60
    return False

def monitor():
    summary={}
    for job in SIZES:
        d=OUT/"jobs"/job
        p=d/"status.json"
        if p.exists(): summary[job]=read(p)
        if (d/"epoch10-brief.json").exists():
            dest=OUT/"milestones"/(job+"-epoch10.json")
            if not dest.exists(): dump(dest,read(d/"epoch10-brief.json"))
    t=summary.get("terran-evrptw",{})
    if t.get("gpu_hours",0)>=24 and not (OUT/"milestones/terran-day1.json").exists():
        import sqlite3
        con=sqlite3.connect(OUT/"jobs/terran-evrptw/events.sqlite")
        n,active=con.execute("SELECT SUM(n),SUM(seconds) FROM updates").fetchone();con.close()
        speed=n/(t["gpu_hours"]*3600) if n else None
        dump(OUT/"milestones/terran-day1.json",dict(gpu_hours=t["gpu_hours"],completed_raw_instances=n,
             update_only_instances_per_second=n/active if active else None,end_to_end_instances_per_second=speed,
             remaining_hours=(1000000-n)/speed/3600 if speed else None,
             eta_utc=datetime.datetime.fromtimestamp(time.time()+(1000000-n)/speed,datetime.timezone.utc).isoformat() if speed else None))
    stamp=datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    live=["# Cus100 三卡训练进度","",f"服务器时间 {stamp}。以下数据由实际 worker 心跳生成。","",
          "| 任务 | 状态 | 当前遍 / 预算 | 本遍已曝光 | 已占卡 h |","|---|---|---:|---:|---:|"]
    for j in SIZES:
        row=summary.get(j,{})
        live.append(f"| {j} | {row.get('status','queued')} | {min(row.get('epoch',0),epochs(j))}/{epochs(j)} | {row.get('offset',0)} | {row.get('gpu_hours',0):.3f} |")
    live+=["","[逐例结果和断点](jobs/) · [EV 第10遍与满24小时回执](milestones/) · [Cus500 资源表](cus500/REPORT.md)"]
    atomic(OUT/"STATUS.md",("\n".join(live)+"\n").encode())
    dump(OUT/"status.json",dict(time=time.time(),jobs=summary))
    return summary

def finish():
    final=[]
    curves=[]
    for j in SIZES:
        d=OUT/"jobs"/j
        c=read(d/"complete.json")
        vs=[read(p) for p in sorted((d/"validation").glob("[0-9]*.json"))]
        assert [v["epoch"] for v in vs]==validations(j)
        assert all(len(v["rows"])==v["val_count"]==300 for v in vs)
        best=c['best']; e=best["epoch"]
        v=next(x for x in vs if x['epoch']==e)
        final.append(dict(job=j,epochs=epochs(j),exposures=c["exposures"],val_count=len(vs),best_epoch=e,
             feasible=v['feasible'],mean_km=v["mean_km"],common_count=best['common_count'],gpu_hours=c['gpu_hours'],
             best=str(d/"best.pt"),last=str(d/"last.pt"),validation=str(d/"validation")))
        for v in vs:
            curves.append({k:v[k] for k in ("job","epoch","feasible","mean_km","seconds","gpu_hours","checkpoint_sha256")})
    evrows=[v for v in curves if v["job"].endswith("evrptw")]
    budget=min(max(v["gpu_hours"] for v in evrows if v["job"]==j) for j in EV.values())
    matched=[max((v for v in evrows if v["job"]==j and v["gpu_hours"]<=budget),key=lambda v:v["gpu_hours"]) for j in EV.values()]
    for dest,records in [("training.csv",final),("validation-curves.csv",curves),("ev-matched-hours.csv",matched)]:
        import io
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records);atomic(OUT/dest,buf.getvalue().encode())
    lines=["# Cus100 正式训练结果","",f"11 项完成。总计 {sum(r['gpu_hours'] for r in final):.2f} 实际占卡小时。",
        "","| 任务 | 最佳遍 | 可行数 / 300 | 均值 km | 共同集 | GPU h |","|---|---:|---:|---:|---:|---:|"]
    for r in final:
        km="—" if r['mean_km'] is None else f"{r['mean_km']:.4f}"
        lines.append(f"| {r['job']} | {r['best_epoch']} | {r['feasible']} | {km} | {r['common_count']} | {r['gpu_hours']:.2f} |")
    lines+=["",f"EV 共同预算 {budget:.4f} GPU h，逐项取不超过该时点的最近一次真实验证。[实际取点](ev-matched-hours.csv)",
            "","[逐项检查点](training.csv) · [完整曲线](validation-curves.csv) · [逐例验证](jobs/) · [Cus500 短测](cus500/REPORT.md)"]
    atomic(OUT/"FINAL.md",("\n".join(lines)+"\n").encode())
    dump(OUT/"complete.json",dict(jobs=11,epochs=sum(r["epochs"] for r in final),validation_passes=len(curves),common_gpu_hours=budget))

def main():
    if not (OUT/"cus500/REPORT.md").is_file(): raise RuntimeError("Cus500 report is required before formal launch")
    if not (OUT/"launch.json").is_file(): raise RuntimeError("missing frozen launch contract")
    lock=(OUT/"supervisor.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=OUT/"dispatch.json"
    attempts=read(path) if path.exists() else {j:[] for j in SIZES}
    active={}
    for j,history in attempts.items():
        if history and history[-1].get("returncode") is None: history[-1]["interrupted"]=True
    while True:
        rev=read(OUT/"provenance/current.json")["commit"]
        for slot,(job,proc,log) in list(active.items()):
            code=proc.poll()
            if code is None: continue
            log.close();del active[slot]
            attempts[job][-1].update(ended=time.time(),returncode=code);dump(path,attempts)
        summary=monitor()
        if all((OUT/"jobs"/j/"complete.json").is_file() for j in SIZES):
            finish();return
        inflight={j for j,_,_ in active.values()}
        occupied=set(active)
        for j,history in attempts.items():
            if not history or j in inflight: continue
            a=history[-1]
            if a.get("returncode") is not None: continue
            pid_live=a.get("boot_id")==Path("/proc/sys/kernel/random/boot_id").read_text().strip() and a.get("starttime") and identity(a["pid"])==a["starttime"]
            if pid_live or job_locked(j):
                inflight.add(j);occupied.add(a["card"])
            elif a.get("interrupted") and not a.get("recovery_seen"):
                a["recovery_seen"]=time.time();dump(path,attempts)
        for slot,uuid in GPU.items():
            if slot in occupied: continue
            choices=[EV[slot]]+([] if slot=="A" else QUEUE)
            # Interrupted jobs resume first on their original card.
            choices=sorted(choices,key=lambda j: not(attempts[j] and attempts[j][-1]["card"]==slot))
            job=next((j for j in choices if j not in inflight and not job_locked(j) and ready(j,attempts[j],rev)),None)
            if not job or gpu_busy(uuid): continue
            py,env=interpreter(job);env["CUDA_VISIBLE_DEVICES"]=uuid
            d=OUT/"jobs"/job;d.mkdir(exist_ok=True,parents=True)
            log=(d/"worker.log").open("a",buffering=1)
            cmd=["flock","-n","/tmp/evb-reserve-"+uuid+".lock",str(py),"-u","-m","learning.campaign.worker",job]
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            attempts[job].append(dict(card=slot,gpu=uuid,started=time.time(),pid=proc.pid,starttime=identity(proc.pid),boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),commit=rev,command=cmd,returncode=None))
            dump(path,attempts);active[slot]=(job,proc,log);inflight.add(job)
        time.sleep(10)

if __name__=="__main__": main()

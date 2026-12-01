"""Native per-task runner with exact exposures, independent validation and restartable checkpoints."""
import argparse
import contextlib
import fcntl
import hashlib
import importlib
import json
import math
import os
import random
import sqlite3
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch

from .protocol import OUT, ROOT, SIZES, SEED, VAL_SEED, atomic, digest, dump, epochs, family, permutation, read, rows, validations, sync_directory
from replay import InvalidRoute, evaluate
from runtime import load_view

def rng_state():
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())

def set_rng(state):
    py,numpy,cpu,cuda=state
    random.setstate(py); np.random.set_state(numpy); torch.set_rng_state(cpu); torch.cuda.set_rng_state_all(cuda)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def write_checkpoint(path, obj):
    tmp=path.with_suffix(".writing")
    with tmp.open("wb") as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
    sync_directory(path.parent)

def alias(source,path):
    if path.exists() and os.path.samefile(source,path):
        return
    tmp=path.with_suffix(".linking")
    tmp.unlink(missing_ok=True)
    os.link(source,tmp)
    os.replace(tmp,path)
    sync_directory(path.parent)

def choose_best(curves):
    counts={e:sum(r["feasible"] for r in rr) for e,rr in curves.items()}
    tied=sorted(e for e,n in counts.items() if n==max(counts.values()))
    distances={e:{r["instance_id"]:r["distance_m"] for r in curves[e] if r["feasible"]} for e in tied}
    common=sorted(set.intersection(*(set(ds) for ds in distances.values())))
    means={e:math.fsum(distances[e][i] for i in common)/len(common) if common else None for e in tied}
    best=min(tied,key=lambda e: (means[e],e)) if common else tied[0]
    return dict(epoch=best,max_feasible=max(counts.values()),tied_epochs=tied,
                common_count=len(common),common_ids=common,mean_distance_m_on_common=means)

class Worker:
    def __init__(self, job):
        self.job=job
        self.folder=OUT/"jobs"/job
        self.folder.mkdir(parents=True,exist_ok=True)
        self.job_lock=(self.folder/"worker.lock").open("a")
        fcntl.flock(self.job_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for sub in ("checkpoints","validation","epochs","faults"):
            (self.folder/sub).mkdir(exist_ok=True)
        self.last=self.folder/"last.pt"
        self.db=sqlite3.connect(self.folder/"events.sqlite",timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
              CREATE TABLE IF NOT EXISTS updates(step INTEGER PRIMARY KEY, epoch INTEGER, n INTEGER, seconds REAL, payload TEXT);
              CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, start REAL, seen REAL, pid INTEGER);
        """)
        self.session=uuid.uuid4().hex
        self.started=time.time()
        self.db.execute("INSERT INTO sessions VALUES(?,?,?,?)",(self.session,self.started,self.started,os.getpid()))
        self.db.commit()
        self.contract=read(OUT/"launch.json")
        path=OUT/"cus100-manifest.json"
        assert digest(path)==self.contract["manifest_sha256"]
        self.manifest=read(path)
        self.train,self.val=rows("train",self.manifest),rows("val",self.manifest)
        assert (len(self.train),len(self.val))==(10000,300)
        self.view=job.split("-")[-1]
        self.epochs=epochs(job)
        self.val_epochs=validations(job)
        self.size=math.prod(SIZES[job])
        self.sig=self.contract["protocol_id"]
        self.actual=read(OUT/"provenance/current.json")["commit"]
        import subprocess
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        dirty=subprocess.check_output(["git","status","--porcelain","--","learning"],cwd=ROOT,text=True)
        tracked_dirty=subprocess.run(["git","diff","HEAD","--quiet"],cwd=ROOT).returncode
        if head!=self.actual or dirty.strip() or tracked_dirty:
            raise RuntimeError("formal worker source differs from the recorded revision")
        self.state=dict(epoch=0,offset=0,step=0,phase="validation")
        self._clock=0.
        self.adapter=None

    def tick(self):
        self.db.execute("UPDATE sessions SET seen=? WHERE id=?",(time.time(),self.session))
        self.db.commit()
        self._clock=self.db.execute("SELECT SUM(seen-start) FROM sessions").fetchone()[0]

    def status(self,status,**extra):
        self.tick()
        dump(self.folder/"status.json",dict(job=self.job,status=status,**self.state,worker_pid=os.getpid(),
                gpu=os.environ["CUDA_VISIBLE_DEVICES"],actual_code=self.actual,gpu_hours=self._clock/3600,updated=time.time(),**extra))

    def save(self):
        write_checkpoint(self.last, dict(protocol_id=self.sig,code=self.actual,job=self.job,state=dict(self.state),
                 model_and_optimizer=self.adapter.state_dict(),rng=rng_state(),saved_at=time.time()))
        self.status("running")

    def init(self):
        seed_all(SEED)
        torch.set_num_threads(1)
        if torch.cuda.device_count()!=1 or "2080 Ti" not in torch.cuda.get_device_name(0):
            raise RuntimeError("worker requires a single visible RTX 2080 Ti")
        self.adapter=importlib.import_module("learning.campaign."+family(self.job)).build(self.job, SEED, self.train)
        config=getattr(self.adapter,"config",None)
        if config is not None:
            dump(self.folder/"config.json",config)
        if self.last.exists():
            obj=torch.load(self.last,map_location="cpu",weights_only=False)
            assert obj["protocol_id"]==self.sig and obj["job"]==self.job
            self.adapter.load_state_dict(obj["model_and_optimizer"])
            self.state=obj["state"]
            set_rng(obj["rng"])
            discarded=self.db.execute("SELECT step,epoch,n,payload FROM updates WHERE step>=? ORDER BY step",(self.state["step"],)).fetchall()
            if discarded:
                dump(self.folder/"faults"/f"{time.time_ns()}-rollback.json",dict(resumed_at=self.state,
                    actual_extra_visits=sum(n for _,_,n,_ in discarded),
                    discarded=[dict(step=step,epoch=epoch,ids=json.loads(payload)["instance_ids"]) for step,epoch,n,payload in discarded]))
            self.db.execute("DELETE FROM updates WHERE step>=?",(self.state["step"],))
            self.db.commit()
        else:
            if self.db.execute("SELECT count(*) FROM updates").fetchone()[0]:
                raise RuntimeError("missing last.pt for existing training journal")
            self.save()
        self.status("running")

    def train_epoch(self):
        epoch=self.state['epoch']
        order=permutation(len(self.train),epoch)
        orderfile=self.folder/"epochs"/f"{epoch:03d}-order.sha256"
        ids=(self.train[i]['instance_id'] for i in order)
        checksum=hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()
        atomic(orderfile,(checksum+"\n").encode())
        while self.state['offset']<len(order):
            start=self.state["offset"]
            part=[self.train[i] for i in order[start:start+self.size]]
            self.active_ids=[r["instance_id"] for r in part]
            step=self.state["step"]
            begin=time.perf_counter()
            info=self.adapter.update(part,epoch,step)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-begin
            if info["instance_ids"]!=self.active_ids or info["optimizer_steps"]<=0:
                raise ValueError("optimizer update or instance exposure order disagrees with the manifest")
            norm, delta = info["grad_norm"], info["parameter_delta"]
            zero = info.get("finite_zero_gradient_update", {})
            verified_zero = (family(self.job)=="road" and zero.get("adam_counters_advanced")
                             and zero["changed_tensors"]>0 and zero["max_parameter_change"]==delta)
            if not math.isfinite(norm) or norm<0 or (norm==0 and not verified_zero):
                raise FloatingPointError(f"unverified gradient norm {norm}")
            if not math.isfinite(delta) or delta<=0:
                raise FloatingPointError(f"parameter_delta={delta}")
            expected_starts=100 if self.job=="terran-evrptw" else 1 if family(self.job)=="ev" else 101 if self.job in ("rrnco-cvrp","rrnco-radar-cvrp") else 100
            expected_steps=12 if self.job=="terran-evrptw" else 1
            if info["trajectories"]!=len(part)*expected_starts or info["optimizer_steps"]!=expected_steps:
                raise ValueError(f"trajectory or optimizer step count mismatch: {info['trajectories']}, {info['optimizer_steps']}")
            if not 0<=info["truncated"]<=info["trajectories"]:
                raise ValueError("invalid trajectory counters")
            if info.get("precision_retries"):
                dest=self.folder/"precision-recovery"/f"step-{step:06d}-{time.time_ns()}.json"
                dump(dest,dict(code=self.actual,epoch=epoch,step=step,instance_ids=self.active_ids,
                               retry_attempts=info["precision_retries"],accepted_actions_sha256=info["actions_sha256"],
                               precision=info["training_precision"],loss_scale=info["loss_scale"],
                               decoder=info["training_decoder"],decoder_diagnostic=info.get("decoder_diagnostic")))
            self.db.execute("INSERT INTO updates VALUES(?,?,?,?,?)",(step,epoch,len(part),elapsed,json.dumps(info,allow_nan=False)))
            self.state.update(offset=start+len(part),step=step+1)
            self.status("training",last_update_seconds=elapsed,last_grad_norm=info['grad_norm'])
            if (step+1)%24==0:
                self.save()
        end_info=self.adapter.end_epoch(epoch)
        records=self.db.execute("SELECT seconds,payload FROM updates WHERE epoch=? ORDER BY step",(epoch,)).fetchall()
        log=[json.loads(s) for _,s in records]
        exposed=[i for u in log for i in u['instance_ids']]
        assert exposed==[self.train[i]['instance_id'] for i in order]
        seconds=math.fsum(x for x,_ in records)
        dump(self.folder/"epochs"/f"{epoch:03d}.json",dict(epoch=epoch,exposures=len(exposed),unique=len(set(exposed)),
                 order_sha256=checksum,updates=len(log),optimizer_steps=sum(u["optimizer_steps"] for u in log),
                 extra_precision_retry_visits=sum(a["source_instances"] for u in log for a in u.get("precision_retries",[])),
                 extra_precision_retry_trajectories=sum(a["trajectories"] for u in log for a in u.get("precision_retries",[])),
                 finite_zero_gradient_updates=sum("finite_zero_gradient_update" in u for u in log),
                 trajectories=sum(u["trajectories"] for u in log),truncated=sum(u["truncated"] for u in log),
                 truncation_rate=sum(u["truncated"] for u in log)/sum(u["trajectories"] for u in log),
                 truncation_overlap=sum(u.get("truncation_overlap",0) for u in log),
                 native_truncated=sum(u.get("native_truncated",0) for u in log),
                 rollout_budget_exhausted=sum(u.get("rollout_budget_exhausted",u["truncated"]) for u in log),
                 actor_trajectories_per_instance=sum(u["trajectories"] for u in log)/len(exposed),
                 training_augmentations_per_instance=1,
                 ppo_trajectory_passes=sum(u["trajectories"]*u.get("ppo_epochs",0) for u in log),
                 ppo_additional_reuses=sum(u["trajectories"]*max(0,u.get("ppo_epochs",1)-1) for u in log),
                 baseline_greedy_trajectories=sum(u.get("baseline_trajectories",0) for u in log),
                 paired_baseline_inferences=2*(sum(len(u.get("baseline_probe_ids",[])) for u in log)+len((end_info or {}).get("baseline_probe_ids",[]))),
                 mean_grad_norm=math.fsum(u["grad_norm"] for u in log)/len(log),
                 max_grad_norm=max(u["grad_norm"] for u in log),update_seconds=seconds,
                 examples_per_second=len(exposed)/seconds,end_epoch=end_info))
        self.state["phase"]="validation"
        self.save()

    def validate(self, epoch):
        dest=self.folder/"validation"/f"{epoch:03d}.json"
        ckpt=self.folder/"checkpoints"/f"epoch-{epoch:03d}.pt"
        if ckpt.exists() and not os.path.samefile(ckpt,self.last) and digest(ckpt)!=digest(self.last):
            tag=str(time.time_ns())
            ckpt.rename(self.folder/"faults"/(tag+"-superseded-"+ckpt.name))
            if dest.exists(): dest.rename(self.folder/"faults"/(tag+"-superseded-"+dest.name))
        if not ckpt.exists():
            alias(self.last,ckpt)
        if dest.exists():
            existing=read(dest)
            if existing["epoch"]!=epoch or existing["checkpoint_sha256"]!=digest(ckpt) or [r["instance_id"] for r in existing["rows"]]!=[r["instance_id"] for r in self.val]:
                dest.rename(self.folder/"faults"/(str(time.time_ns())+"-stale-validation-"+dest.name))
        if not dest.exists():
            saved=rng_state()
            result=[]
            t0=time.perf_counter()
            try:
                for i,row in enumerate(self.val):
                    self.active_ids=[row["instance_id"]]
                    seed=VAL_SEED+i
                    seed_all(seed)
                    data=self.adapter.validate(row,seed)
                    assert data["instance_id"]==row["instance_id"]
                    task=load_view(Path(row['path']),self.view)
                    routes_=data.get("routes") or []
                    try:
                        rep=evaluate(task,routes_)
                    except InvalidRoute as exc:
                        if data.get("feasible"):
                            raise ValueError(f"adapter reported a feasible route rejected by shared replay: {exc}") from exc
                        rep=dict(valid=False,reason=str(exc) if routes_ else data.get("reason","empty solution"))
                    if rep["valid"] and data.get("distance_m") is not None and not math.isclose(
                            rep["distance_m"],float(data["distance_m"]),rel_tol=2e-6,abs_tol=0.1):
                        raise ValueError(f"validation reward and source distance mismatch: {row['instance_id']}")
                    result.append(dict(instance_id=row['instance_id'],city=row['city'],input_sha256=row['sha256'],
                        seed=seed,feasible=bool(rep['valid']),distance_m=rep.get('distance_m'),routes=routes_,
                        reason=rep.get('reason'),native_feasible=data.get("feasible"),native_reason=data.get("reason"),
                        candidates=data.get("candidates"),truncated=data.get("truncated"),
                        native_success=data.get("native_success"),native_verifier=data.get("native_verifier"),
                        starts=data.get("starts"),augmentations=data.get("augmentations",data.get("augment")),
                        feasible_candidates=data.get("feasible_candidates")))
                    if i%25==0:
                        self.status("validating",validated=i+1)
            finally:
                set_rng(saved)
            self.tick()
            feasible=[r["distance_m"] for r in result if r['feasible']]
            dump(dest,dict(job=self.job,epoch=epoch,code=self.actual,checkpoint_sha256=digest(ckpt),
                 val_count=len(result),feasible=len(feasible),mean_km=math.fsum(feasible)/len(feasible)/1000 if feasible else None,
                 seconds=time.perf_counter()-t0,gpu_hours=self._clock/3600,rows=result))
        history={int(p.stem):read(p)["rows"] for p in self.folder.joinpath("validation").glob("[0-9]*.json")
                 if int(p.stem)<=epoch and (self.job!="chen-evrptw" or int(p.stem)>=51)}
        if history:
            selected=choose_best(history)
            best=self.folder/"checkpoints"/f"epoch-{selected['epoch']:03d}.pt"
            alias(best,self.folder/"best.pt")
            dump(self.folder/"best.json",selected)

    def run(self):
        self.init()
        while self.state["epoch"]<=self.epochs:
            epoch=self.state["epoch"]
            if self.state["phase"]=="train":
                self.train_epoch()
            if epoch in self.val_epochs:
                self.validate(epoch)
            if self.job=="chen-evrptw" and epoch==50:
                alias(self.last,self.folder/"stage-soft-complete.pt")
            if epoch==10 and family(self.job)=="ev":
                v=read(self.folder/"validation"/"010.json")
                e=read(self.folder/"epochs"/"010.json")
                dump(self.folder/"epoch10-brief.json",{**e,"feasible":v["feasible"],"val":v["val_count"],"feasible_rate":v["feasible"]/v["val_count"],
                     "mean_km":v["mean_km"],"gpu_hours":v["gpu_hours"],"epoch11_stage":"soft" if self.job=="chen-evrptw" else self.job})
            self.state.update(epoch=epoch+1,offset=0,phase="train")
            self.save()
        self.status("complete")
        dump(self.folder/"complete.json",dict(job=self.job,epochs=self.epochs,exposures=self.epochs*10000,
               val_epochs=self.val_epochs,best=read(self.folder/"best.json"),gpu_hours=self._clock/3600,
               code=self.actual,last_sha256=digest(self.last),best_sha256=digest(self.folder/"best.pt")))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=SIZES)
    w=Worker(p.parse_args().job)
    try:
        w.run()
    except BaseException as ex:
        fault=dict(error=repr(ex),traceback=traceback.format_exc(),instance_ids=getattr(w,"active_ids",[]),
                   state=w.state,code=w.actual,time=time.time())
        if getattr(w.adapter,"recovery_evidence",None):
            fault["precision_retries"] = w.adapter.recovery_evidence
        tag=str(time.time_ns())
        dump(w.folder/"faults"/(tag+".json"),fault)
        if w.adapter is not None:
            try:
                write_checkpoint(w.folder/"faults"/(tag+".pt"),dict(replay_from="last.pt",trainer=w.adapter.state_dict(),
                    rng=rng_state(),failed_at=w.state,instance_ids=fault["instance_ids"]))
            except Exception as save_error:
                dump(w.folder/"faults"/(tag+"-capture-error.json"),dict(error=repr(save_error)))
        w.status("fault",error=repr(ex))
        raise

if __name__=="__main__":
    main()

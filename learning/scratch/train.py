"""Single-GPU Cus100 scratch training with an epoch/update journal and full checkpoints."""
import argparse
import fcntl
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import traceback
import uuid

import torch

from learning.campaign.protocol import ROOT, SEED, digest, dump, family, permutation, read
from learning.campaign.worker import alias, choose_best, rng_state, seed_all, set_rng, write_checkpoint
from .contract import CONFIG, TASKS, manifests, object_hash, release_sha
from .curves import render, summarize_updates

def adam_options(job, path, sha):
    if job != "terran-evrptw":
        if path:
            raise ValueError("PPO selection applies only to TERRAN")
        return {}
    choice = read(path)
    if (choice["schema"] != "terran-cycle-v2" or choice["release_sha"] != sha or
        choice["gpu_name"] != torch.cuda.get_device_name() or "A6000" not in choice["gpu_name"]):
        raise ValueError("TERRAN requires a measured RTX A6000 cycle sweep for this release")
    options = choice["selected"]
    fixed = TASKS[job]["ppo"]
    if (set(options) != {"collection_batch","ppo_update_instances","ppo_step_chunk_size","ppo_epochs"}
        or options["collection_batch"] != fixed["collection_batch"] or options["ppo_epochs"] != fixed["ppo_epochs"]
        or options["ppo_update_instances"] not in fixed["update_candidates"] or options["ppo_step_chunk_size"] <= 0):
        raise ValueError("invalid TERRAN choice")
    successes = [r for r in choice["candidates"] if r["status"]=="ok"]
    tried = [r["settings"]["ppo_update_instances"] if r["status"]=="ok" else r["update_instances"] for r in choice["candidates"]]
    if (sorted(tried)!=fixed["update_candidates"] or not successes or
        choice["manifest_sha256"]!=read(CONFIG)["manifest_sha256"] or choice["max_steps"]!=fixed["train_max_steps"]):
        raise ValueError("incomplete A6000 sweep")
    best = max(successes,key=lambda r:(r["instances_per_second"],-r["peak_reserved_mib"],-r["peak_allocated_mib"]))
    if best["settings"]!=options or any(r["release_sha"]!=sha for r in successes):
        raise ValueError("TERRAN choice differs from the observed complete-cycle measurements")
    return options

class Worker:
    def __init__(self, args):
        self.job = args.job
        self.spec = TASKS[self.job]
        self.folder = args.out / "jobs" / self.job
        self.folder.mkdir(parents=True,exist_ok=True)
        self.lock = (self.folder/"worker.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("training requires exactly one visible GPU")
        self.code = release_sha()
        self.gpu = torch.cuda.get_device_name()
        runtime = self.spec["runtime"]
        expected_torch = "2.5.1+cu121" if runtime=="maojie" else "2.7.0+cu126"
        if str(torch.__version__) != expected_torch:
            raise ValueError(f"expected Torch {expected_torch}, got {torch.__version__}")
        if runtime in ("rf","road"):
            from importlib.metadata import version
            if version("rl4co") != ("0.7.0" if runtime=="rf" else "0.6.0"):
                raise ValueError("wrong RL4CO version")
        self.delivery = args.delivery
        self.options = adam_options(self.job, args.ppo_choice, self.code)
        self.cfg_sha = digest(CONFIG)
        self.run_sha = object_hash(dict(job=self.job, seed=SEED, release=self.code, config=self.cfg_sha, options=self.options))
        self.last = self.folder/"last.pt"
        self.train = manifests(args.data_root)["train"]
        self.data_root = args.data_root
        for sub in ("checkpoints","epochs","validation","faults","milestones"):
            (self.folder/sub).mkdir(exist_ok=True)
        self.db = sqlite3.connect(self.folder/"events.sqlite", timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""CREATE TABLE IF NOT EXISTS updates(step INTEGER PRIMARY KEY, epoch INTEGER, elapsed REAL, payload TEXT);
            CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,start REAL,seen REAL);""")
        self.elapsed_before = self.db.execute("SELECT coalesce(sum(seen-start),0) FROM sessions").fetchone()[0]
        self.session = uuid.uuid4().hex
        self.start = time.time()
        self.db.execute("INSERT INTO sessions VALUES(?,?,?)",(self.session,self.start,self.start))
        self.db.commit()
        self.adapter = None
        self.run_id = self.job+"-"+uuid.uuid4().hex
        self.state = dict(epoch=1, offset=0, step=0, phase="train", epoch_start_gpu_hours=0., exposures=0, optimizer_steps=0)
        self.head = dict(job=self.job, initialization="scratch", release_sha=self.code, code=self.code,
                         protocol_id=self.cfg_sha, config_sha256=self.cfg_sha, run_config_sha256=self.run_sha)
        self.active_ids = []

    def hours(self):
        return (self.elapsed_before + time.time()-self.start)/3600

    def status(self, label, **extra):
        self.db.execute("UPDATE sessions SET seen=? WHERE id=?",(time.time(),self.session))
        self.db.commit()
        dump(self.folder/"status.json",dict(**self.head,run_id=self.run_id,**self.state,status=label,
             gpu_hours=self.hours(),gpu_name=self.gpu,gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
             updated=time.time(),pid=os.getpid(),**extra))

    def save(self):
        write_checkpoint(self.last,dict(**self.head,state=self.state.copy(),run_id=self.run_id,
             adapter_options=self.options,model_and_optimizer=self.adapter.state_dict(),rng=rng_state()))
        dump(self.folder/"last.json",dict(**self.head,run_id=self.run_id,**self.state,last_sha256=digest(self.last)))

    def restore(self, fresh=False):
        seed_all(SEED)
        torch.set_num_threads(1)
        self.adapter = importlib.import_module("learning.campaign."+family(self.job)).build(
            self.job,SEED,self.train,initialization="scratch",train_epochs=1000,**self.options)
        if self.last.exists():
            packet = torch.load(self.last,map_location="cpu",weights_only=False)
            if any(packet.get(k)!=v for k,v in self.head.items()) or packet["adapter_options"]!=self.options:
                raise ValueError("checkpoint differs from this scratch run")
            self.run_id = packet["run_id"]
            self.state = packet["state"]
            self.adapter.load_state_dict(packet["model_and_optimizer"])
            set_rng(packet["rng"])
            discarded = [(i,e,elapsed,json.loads(log)["instance_ids"]) for i,e,elapsed,log in self.db.execute(
                "SELECT step,epoch,elapsed,payload FROM updates WHERE step >= ? ORDER BY step",(self.state["step"],))]
            if discarded:
                dump(self.folder/"faults"/f"rollback-{time.time_ns()}.json",dict(run_id=self.run_id,
                     restored_step=self.state["step"],extra_exposures=sum(len(ids) for _,_,_,ids in discarded),
                     extra_update_seconds=math.fsum(sec for _,_,sec,_ in discarded),
                     discarded=[dict(step=i,epoch=e,instance_ids=ids) for i,e,_,ids in discarded]))
            self.db.execute("DELETE FROM updates WHERE step >= ?",(self.state["step"],))
            if self.db.execute("SELECT COUNT(*) FROM updates").fetchone()[0] != self.state["step"]:
                raise ValueError("resume needs the complete original update journal alongside last.pt")
            self.db.commit()
        elif fresh:
            if self.db.execute("SELECT count(*) FROM updates").fetchone()[0] or (self.folder/"run.json").exists():
                raise ValueError("existing run has lost its checkpoint")
            self.save()
        else:
            raise FileNotFoundError(self.last)
        dump(self.folder/"run.json",dict(**self.head,run_id=self.run_id,config=self.spec,adapter_options=self.options,
             adapter_config=self.adapter.config,train_count=10000,epochs=1000,seed=SEED,gpu_name=self.gpu))

    def update_epoch(self):
        epoch = self.state["epoch"]
        indices = permutation(len(self.train),epoch)
        batch = self.spec["effective_batch"]
        while self.state["offset"] < len(indices):
            offset = self.state["offset"]
            rows = [self.train[i] for i in indices[offset:offset+batch]]
            self.active_ids = [r["instance_id"] for r in rows]
            step = self.state["step"]
            start = time.perf_counter()
            receipt = self.adapter.update(rows,epoch,step)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            count = len(rows)
            expected_steps = self.options["ppo_epochs"]*math.ceil(count/self.options["ppo_update_instances"]) if self.options else 1
            if (receipt["instance_ids"]!=self.active_ids or receipt["trajectories"]!=count*self.spec["train_starts"]
                or receipt["optimizer_steps"]!=expected_steps or receipt.get("reward_weight",count)!=count):
                raise ValueError("native update counts or source IDs disagree with the frozen batch")
            if not all(math.isfinite(receipt[k]) for k in ("reward","loss","learning_rate","grad_norm","parameter_delta")):
                raise FloatingPointError("nonfinite update")
            if receipt["parameter_delta"]<=0 or (receipt["grad_norm"]<=0 and not receipt.get("finite_zero_gradient_update")):
                raise FloatingPointError("update produced no verified parameter change")
            self.db.execute("INSERT INTO updates VALUES(?,?,?,?)",(step,epoch,seconds,json.dumps(receipt,allow_nan=False)))
            self.state.update(step=step+1,offset=offset+count,exposures=self.state["exposures"]+count,
                              optimizer_steps=self.state["optimizer_steps"]+expected_steps)
            self.status("training",last_update_seconds=seconds,stage=receipt["stage"],loss=receipt["loss"],reward=receipt["reward"])
            if step == 0 or self.state["step"]%24==0:
                self.save()
        end_info = self.adapter.end_epoch(epoch)
        if end_info:
            dump(self.folder/"epoch-state"/f"{epoch:04d}.json",dict(epoch=epoch,run_id=self.run_id,native=end_info))
        updates = [json.loads(s) for s, in self.db.execute("SELECT payload FROM updates WHERE epoch=? ORDER BY step",(epoch,))]
        sequence = [i for u in updates for i in u["instance_ids"]]
        if sequence != [self.train[i]["instance_id"] for i in indices]:
            raise ValueError("epoch exposure sequence differs")
        summary = summarize_updates(updates)
        dump(self.folder/"epochs"/f"{epoch:04d}.json",dict(epoch=epoch,run_id=self.run_id,**summary,
             cumulative_exposures=self.state["exposures"],cumulative_updates=self.state["optimizer_steps"],
             gpu_hours=self.hours(),epoch_train_gpu_hours=self.hours()-self.state["epoch_start_gpu_hours"],
             train_order_sha256=hashlib.sha256(("\n".join(sequence)+"\n").encode()).hexdigest()))
        self.state["phase"] = "epoch_complete"
        self.save()

    def validate(self):
        epoch = self.state["epoch"]
        ckpt = self.folder/"checkpoints"/f"epoch-{epoch:04d}.pt"
        alias(self.last,ckpt)
        expected = digest(ckpt)
        dest = self.folder/"validation"/f"{epoch:04d}.json"
        if not dest.exists() or read(dest).get("checkpoint_sha256") != expected:
            self.status("validating")
            self.adapter = None
            gc.collect()
            torch.cuda.empty_cache()
            command = [sys.executable,"-B","-m","learning.scratch_eval.validation","--job",self.job,
                       "--checkpoint",str(ckpt),"--manifest",str(ROOT/read(CONFIG)["manifest"]),
                       "--data-root",str(self.data_root),"--out",str(dest)]
            subprocess.run(command,cwd=ROOT,check=True)
            self.restore()
        result = read(dest)
        if (result["checkpoint_sha256"]!=expected or result["epoch"]!=epoch or result["run_id"]!=self.run_id or
                result["val_count"]!=300 or len(result["rows"])!=300):
            raise ValueError("validation receipt identity differs")
        eligible = self.spec.get("stages",{}).get("first_eligible",50)
        history = {int(p.stem):read(p)["rows"] for p in (self.folder/"validation").glob("*.json")
                   if eligible<=int(p.stem)<=epoch and int(p.stem)%50==0}
        if history:
            selected = choose_best(history)
            best = self.folder/"checkpoints"/f"epoch-{selected['epoch']:04d}.pt"
            alias(best,self.folder/"best.pt")
            dump(self.folder/"best.json",dict(**self.head,run_id=self.run_id,**selected,best_sha256=digest(best)))

    def run(self):
        self.restore(fresh=True)
        self.status("running")
        while self.state["epoch"]<=1000:
            epoch = self.state["epoch"]
            if self.state["phase"]=="train":
                self.update_epoch()
            if epoch%50==0:
                self.validate()
            render(self.folder,self.job,self.spec["reward"])
            if epoch==300:
                from shutil import copyfile
                place=self.folder/"milestones/epoch-0300"
                place.mkdir(exist_ok=True)
                for name in ("train_curve.csv","val_curve.csv","train_curves.png","val_curves.png","best.json"):
                    copyfile(self.folder/name,place/name)
                copyfile(self.folder/"validation/0300.json",place/"validation.json")
                dump(place/"receipt.json",dict(**self.head,run_id=self.run_id,epoch=300,exposures=self.state["exposures"],
                     optimizer_steps=self.state["optimizer_steps"],gpu_hours=self.hours()))
                if self.delivery:
                    from .coordinate import export
                    export(self.folder,self.delivery/"training"/self.job/"epoch-0300",milestone=True)
            self.state.update(epoch=epoch+1,offset=0,phase="train",epoch_start_gpu_hours=self.hours())
            self.save()
        epochs = list(sorted((self.folder/"epochs").glob("*.json")))
        vals = sorted(int(p.stem) for p in (self.folder/"validation").glob("*.json"))
        if (len(epochs)!=1000 or vals!=list(range(50,1001,50)) or self.state["exposures"]!=10_000_000):
            raise ValueError("incomplete scratch run")
        best = read(self.folder/"best.json")
        self.status("complete")
        dump(self.folder/"complete.json",dict(**self.head,run_id=self.run_id,epochs=1000,exposures=self.state["exposures"],
             optimizer_steps=self.state["optimizer_steps"],best_epoch=best["epoch"],best_sha256=digest(self.folder/"best.pt"),
             last_sha256=digest(self.last),gpu_hours=self.hours(),validation_epochs=vals))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job",required=True,choices=TASKS)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--data-root",required=True,type=Path)
    p.add_argument("--ppo-choice",type=Path)
    p.add_argument("--delivery",type=Path)
    worker=Worker(p.parse_args())
    try:
        worker.run()
    except Exception as error:
        dump(worker.folder/"faults"/f"{time.time_ns()}.json",dict(error=repr(error),traceback=traceback.format_exc(),
             state=worker.state,instance_ids=worker.active_ids,run_id=worker.run_id))
        worker.status("fault",error=repr(error))
        raise

if __name__=="__main__":
    main()

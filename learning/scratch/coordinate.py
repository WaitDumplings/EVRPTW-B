"""Gather absolute-epoch curves and releases of scratch checkpoints and tests on NPG6."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from learning.campaign.protocol import ROOT, digest, dump, read
from .contract import CONFIG, HOSTS, TASKS, release_sha
from .curves import write_csv

FILES = ("run.json","train_curve.csv","val_curve.csv","train_curves.png","val_curves.png","best.json","complete.json")
def export(folder, dest, milestone=False):
    if milestone:
        source=folder/"milestones/epoch-0300"
        names=("train_curve.csv","val_curve.csv","train_curves.png","val_curves.png","best.json","validation.json","receipt.json")
    else:
        source=folder
        names=FILES
    dest.mkdir(parents=True,exist_ok=True)
    for name in names:
        src=source/name
        tmp=dest/(name+".part")
        shutil.copyfile(src,tmp)
        os.replace(tmp,dest/name)
    if milestone:
        shutil.copyfile(folder/"run.json",dest/"run.json")

def collect(a, sha, cache):
    records, missing, metadata = {}, [], {}
    for job,spec in TASKS.items():
        folder=a.out/"jobs"/job
        portions=sorted((a.delivery/"training"/job).glob("*/run.json"))
        if spec["host"]=="NPG6" and (folder/"run.json").is_file():
            portions.append(folder/"run.json")
        curr={}
        final=None
        stages={"train":{},"val":{}}
        for runfile in portions:
            run=read(runfile)
            if (run["release_sha"]!=sha or run["config_sha256"]!=digest(CONFIG)
                or run["initialization"]!="scratch" or run["job"]!=job):
                raise ValueError(f"foreign training receipt {runfile}")
            if curr and curr["run_id"]!=run["run_id"]:
                raise ValueError(f"conflicting run IDs for {job}")
            curr=run
            finished=runfile.parent/"complete.json"
            if finished.exists():
                rec=read(finished)
                if (any(rec[k]!=run[k] for k in ("job","run_id","config_sha256","release_sha","run_config_sha256"))
                    or rec["epochs"]!=1000 or rec["exposures"]!=10_000_000):
                    raise ValueError(f"unexpected training completion {finished}")
                final=rec
            for name,series in stages.items():
                path=runfile.parent/(name+"_curve.csv")
                if not path.exists():
                    continue
                with path.open() as f:
                    for row in csv.DictReader(f):
                        epoch=int(row["epoch"])
                        if (row["run_id"]!=run["run_id"] or not 1<=epoch<=1000 or
                            name=="val" and epoch%50 or name=="train" and int(row["exposures"])!=10000):
                            raise ValueError(f"unexpected epoch record {path}:{epoch}")
                        if epoch in series and series[epoch]!={k:v for k,v in row.items() if v!=""}:
                            raise ValueError(f"disagreeing absolute epoch {job}/{name}/{epoch}")
                        series[epoch]={k:v for k,v in row.items() if v!=""}
        if not curr:
            missing.append(job)
            continue
        for name,series in stages.items():
            for epoch,row in sorted(series.items()):
                records[job,name,epoch]=dict(job=job,host=spec["host"],**row)
        names=sorted(stages["train"])
        metadata[job]=dict(run_id=curr["run_id"],epochs_received=len(names),latest_epoch=max(names,default=0),
                           exposures=sum(int(r["exposures"]) for r in stages["train"].values()),
                           optimizer_steps=sum(int(r["optimizer_steps"]) for r in stages["train"].values()),
                           gpu_hours=max((float(r["gpu_hours"]) for r in stages["train"].values()),default=0),
                           val_epochs_received=sorted(stages["val"]),missing_epochs_through_latest=sorted(set(range(1,max(names,default=0)+1))-set(names)))
        if final:
            metadata[job].update(gpu_hours=final["gpu_hours"],best_epoch=final["best_epoch"],
                                 best_sha256=final["best_sha256"],last_sha256=final["last_sha256"])
        if names and names[-1]>=300 and 300 in stages["val"] and (job,300) not in cache:
            dest=a.delivery/"milestones"/job/"epoch-0300"
            source=folder/"milestones/epoch-0300" if spec["host"]=="NPG6" else a.delivery/"training"/job/"epoch-0300"
            if (source/"receipt.json").exists():
                dest.mkdir(parents=True,exist_ok=True)
                for p in source.iterdir():
                    if p.is_file():
                        shutil.copyfile(p,dest/p.name)
                dump(dest/"report.json",dict(job=job,release_sha=sha,run_id=curr["run_id"],training=stages["train"][300],
                     validation=stages["val"][300],continuation_target=1000))
                cache.add((job,300))
                print(f"EPOCH 300: {job} report {dest}",flush=True)
    for name in ("train","val"):
        write_csv(a.delivery/"global"/(name+"_curve.csv"),[v for (j,n,e),v in records.items() if n==name])
    return metadata,missing

def run(args):
    sha=release_sha()
    (args.delivery/"global").mkdir(parents=True,exist_ok=True)
    lock=(args.delivery/".coordinator.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cache=set()
    gate=args.delivery/"test-ready.json"
    def ev(*params):
        subprocess.run([sys.executable,"-B","-m","learning.scratch_eval",*map(str,params)],cwd=ROOT,check=True)
    while True:
        try:
            meta,missing=collect(args,sha,cache)
            indices=args.delivery/"indices"
            selected=sorted(j for j in TASKS if (indices/(j+".json")).is_file())
            if len(selected)==11 and not gate.exists():
                ev("gate","--receipts",indices,"--out",gate)
            returns={host:args.delivery/"summary"/host/"records.jsonl" for host in HOSTS}
            present=[h for h,p in returns.items() if p.is_file()]
            phase="testing" if gate.exists() else "training"
            complete_dir=args.delivery/"summary/all"
            if gate.exists() and len(present)==4 and not (complete_dir/"audit.json").exists():
                ev("merge","--scope","all","--gate",gate,"--inputs",*returns.values(),
                   "--data-root",args.data_root,"--deps",args.deps,"--out",complete_dir)
            if (complete_dir/"audit.json").exists() and len(meta)==11 and all(
                m["epochs_received"]==1000 and len(m["val_epochs_received"])==20 for m in meta.values()):
                phase="complete"
            live={job:read(args.out/"jobs"/job/"status.json") for job in HOSTS["NPG6"]
                  if (args.out/"jobs"/job/"status.json").is_file()}
            dump(args.delivery/"global/status.json",dict(phase=phase,release_sha=sha,jobs=meta,npg6_live=live,
                 no_training_return=missing,selected_checkpoints=selected,test_gate=str(gate) if gate.exists() else None,
                 test_hosts_received=present,updated=time.time()))
            if phase=="complete":
                dump(args.delivery/"global/complete.json", dict(release_sha=sha,training_jobs=len(meta),
                     test_audit=read(complete_dir/"audit.json"),overall_training_exposures=sum(m["exposures"] for m in meta.values())))
            if phase=="complete" or args.once:
                break
        except Exception as e:
            dump(args.delivery/"global/coordinator-error.json",dict(time=time.time(),error=repr(e)))
            if args.once:
                raise
            print(f"coordinator is waiting for corrected receipts: {e}",flush=True)
        time.sleep(60)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--delivery",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--deps",type=Path,required=True)
    p.add_argument("--once",action="store_true")
    run(p.parse_args())

if __name__=="__main__":
    main()

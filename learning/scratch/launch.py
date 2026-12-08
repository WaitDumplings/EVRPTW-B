"""Run a host's training queue, resume its original jobs, then await the global test gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from learning.campaign.protocol import ROOT, digest, dump, read
from .contract import CONFIG, FREEZE, HOSTS, TASKS, manifests, release_sha, verify_native

def worker_env(args, job, gpu_uuid):
    runtime = TASKS[job]["runtime"]
    paths = [ROOT]
    py = args.ev_python
    if runtime != "maojie":
        py = args.env_root/"native-gpu27/bin/python"
        front = args.env_root/"road-packages" if runtime=="road" else args.deps/"learning/routefinder"
        paths = [front,args.env_root/"native-gpu27-deps",ROOT]
    env = {**os.environ, "CUDA_DEVICE_ORDER":"PCI_BUS_ID", "CUDA_VISIBLE_DEVICES":gpu_uuid,
           "PYTHONHASHSEED":"1234", "PYTHONDONTWRITEBYTECODE":"1", "PYTHONUNBUFFERED":"1",
           "EVB_DEPS":str(args.deps),"EVRPTWD_READER":str(args.deps/"learning/EVRPTW-D-HF"),
           "EVB_RELEASE":str(args.data_root),"PYTHONPATH":os.pathsep.join(map(str,paths))}
    if not job.endswith("evrptw"):
        env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","RAYON_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS","ARROW_IO_THREADS","OMP_THREAD_LIMIT","BLIS_NUM_THREADS"):
        env[k]="1"
    return str(py),env

def command(args, action, *extra):
    subprocess.run([str(args.ev_python),"-B","-m","learning.scratch_eval",action,*map(str,extra)],cwd=ROOT,check=True)

def train_one(args, job, gpu):
    folder = args.out/"jobs"/job
    folder.mkdir(parents=True,exist_ok=True)
    gpu_uuid = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    py,env = worker_env(args,job,gpu_uuid)
    cmd = [py,"-Bu","-m","learning.scratch.train","--job",job,"--out",str(args.out),"--data-root",str(args.data_root),"--delivery",str(args.delivery)]
    if job=="terran-evrptw":
        if args.ppo_choice is None:
            raise ValueError("A6000 training needs --ppo-choice from the full-cycle sweep")
        cmd.extend(["--ppo-choice",str(args.ppo_choice)])
    # Retain the slot while retrying a recoverable interruption. A reboot starts
    # a new supervisor, which loads last.pt and the original sqlite journal.
    with (folder/"worker.log").open("a",buffering=1) as stream:
        for attempt in range(2):
            if (folder/"complete.json").exists():
                break
            with open("/tmp/evb-reserve-"+gpu_uuid+".lock","a") as lease:
                fcntl.flock(lease,fcntl.LOCK_EX)
                while subprocess.check_output(["nvidia-smi","-i",gpu_uuid,"--query-compute-apps=pid",
                                              "--format=csv,noheader,nounits"],text=True).strip():
                    time.sleep(15)
                entry=dict(job=job,uuid=gpu_uuid,index=gpu,command=cmd,start=time.time(),release_sha=args.sha)
                print(shlex.join(cmd),file=stream,flush=True)
                stamp=str(time.time_ns())
                record=folder/"dispatch"/(stamp+".json")
                dump(record,entry)
                code=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
                dump(record,dict(**entry,returncode=code,ended=time.time()))
            if code==0:
                break
            if attempt==0:
                time.sleep(30)
        if not (folder/"complete.json").is_file():
            raise RuntimeError(f"{job} worker failed twice; see {folder/'worker.log'}")
    receipt=read(folder/"complete.json")
    if receipt["release_sha"]!=args.sha or receipt["exposures"]!=10_000_000:
        raise ValueError(f"invalid completion for {job}")

def emit_index(args,job):
    from .coordinate import export
    export(args.out/"jobs"/job,args.delivery/"training"/job/"final")
    command(args,"index","--job-dir",args.out/"jobs"/job,"--out",args.delivery/"indices"/(job+".json"))

def train_host(args):
    assigned = HOSTS[args.host]
    # A single supervisor owns the queue. The extra NPG6 job is submitted
    # once, to the first GPU that finishes its assigned training.
    queue = list(assigned[len(args.gpus):])
    failures = []
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        live = {pool.submit(train_one,args,j,g):(j,g) for j,g in zip(assigned,args.gpus)}
        while live:
            finished = next(as_completed(live))
            job,gpu = live.pop(finished)
            try:
                finished.result()
                if queue:
                    next_job = queue.pop(0)
                    live[pool.submit(train_one,args,next_job,gpu)]=(next_job,gpu)
                emit_index(args,job)
            except Exception as e:
                failures.append((job,repr(e)))
                print(f"{job}: {e}",flush=True)
    if failures or queue:
        raise RuntimeError(f"training or index failure {failures}; queued {queue}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["verify","train","campaign"])
    p.add_argument("--host",choices=HOSTS,required=True)
    for option in ("out","delivery","deps","data-root","env-root","ev-python"):
        p.add_argument("--"+option,type=Path,required=True)
    p.add_argument("--ppo-choice",type=Path)
    p.add_argument("--gpus",type=int,nargs="+",required=True)
    a=p.parse_args()
    for name in ("out","delivery","deps","data_root","env_root","ev_python","ppo_choice"):
        if getattr(a,name) is not None:
            # Keep the interpreter's venv path, including its symlink.
            setattr(a,name,getattr(a,name).expanduser().absolute())
    if len(set(a.gpus))!=len(a.gpus) or len(a.gpus)!=(1 if a.host=="A6000" else 3):
        p.error("incorrect host slot count or duplicate GPU ID")
    a.sha = release_sha()
    native = verify_native(a.deps)
    m = manifests(a.data_root,verify_files=True)
    cards = [subprocess.check_output(["nvidia-smi","-i",str(g),"--query-gpu=uuid,name","--format=csv,noheader"],
                                     text=True).strip() for g in a.gpus]
    if a.host=="NPG6" and any("2080 Ti" not in card for card in cards):
        raise ValueError(cards)
    if a.host=="A6000" and "RTX A6000" not in cards[0]:
        raise ValueError(cards)
    dump(a.out/"provenance"/(a.host+".json"),dict(host=a.host,release_sha=a.sha,configuration_sha256=digest(CONFIG),
         native=native,native_index_sha256=digest(FREEZE/"native-source-index.json"),train=len(m["train"]),val=len(m["val"]),cards=cards))
    print(f"{a.host} verified {a.sha}, {len(m['train'])} train / {len(m['val'])} val, cards {cards}",flush=True)
    if a.action=="verify":
        return
    with (a.out/(a.host+".lock")).open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train_host(a)
        if a.action=="campaign":
            gate=a.delivery/"test-ready.json"
            while not gate.is_file():
                time.sleep(60)
            dest=a.delivery/"test"/a.host
            command(a,"test","--host",a.host,"--gate",gate,"--jobs-root",a.out/"jobs",
                    "--deps",a.deps,"--data-root",a.data_root,"--env-root",a.env_root,
                    "--ev-python",a.ev_python,"--gpus",*a.gpus,"--out",dest)
            command(a,"merge","--scope",a.host,"--gate",gate,"--inputs",dest,"--data-root",a.data_root,
                    "--deps",a.deps,"--out",a.delivery/"summary"/a.host)

if __name__=="__main__":
    main()

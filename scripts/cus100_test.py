"""Verify frozen Cus100 inputs, or run the three independent slots of a host role."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import io
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile

TOOLS = Path(__file__).resolve().parents[1] / "learning/cus100_test"
sys.path.insert(0,str(TOOLS))
from protocol import FREEZE, ROOT, atomic, git, read, release_head, sha

def verify(args,cfg):
    slots = cfg["hosts"][args.host]
    jobs = {task["job"] for slot in slots for task in slot}
    weights = read(FREEZE / "weights.json")
    native = read(FREEZE / "environment/native-sources.json")
    sources = {"EVRPTW-D-HF"}
    author = read(FREEZE / "training/launch.json")["weights"]
    for job in jobs:
        model, view = job.rsplit("-",1)
        sources.add({"pomo":"POMO","rf":"routefinder","rrnco":"real-routing-nco","rrnco-radar":"RADAR","matnet-radar":"RADAR",
                     "chen":"EVRPTW_DB_ICLR","lin":"EVRPTW_DB_ICLR","terran":"EVRPTW_DB_ICLR"}[model])
        if job in author:
            weight=author[job]
            if sha(args.deps / Path(weight["file"]).relative_to(".deps"))!=weight["sha256"]:
                raise ValueError(f"native initialization hash mismatch: {job}")
        if git("cat-file","-t",cfg["jobs"][job]["revision"])!="commit":
            raise ValueError(f"historical adapter revision unavailable for {job}")
    for name in sorted(sources):
        path = args.deps / "learning" / name
        if git("rev-parse","HEAD",cwd=path)!=native[name]["commit"] or subprocess.run(["git","-C",str(path),"diff","--quiet","HEAD","--"]).returncode:
            raise ValueError(f"native source mismatch: {name}")
    checked=[]
    for j,w in weights.items():
        path=args.weights_root / w["file"]
        if j in jobs or path.exists():
            if sha(path)!=w["sha256"]:
                raise ValueError(f"best hash mismatch: {j}")
            checked.append(j)
    dataset_sha=sha(args.data_root/"index.parquet")
    for split in ("test1","test2"):
        m=read(FREEZE/f"instances-{split}.json")
        rows=m["rows"]
        if m["index_sha256"]!=dataset_sha or len(rows)!=500 or len({r["instance_id"] for r in rows})!=500:
            raise ValueError(f"dataset index or frozen manifest mismatch: {split}")
        for i,r in enumerate(rows):
            if r["ordinal"]!=i or r["split"]!=split or r["seed"]!=5678+i or r["n"]!=100 or sha(args.data_root/r["relative_path"])!=r["sha256"]:
                raise ValueError(f"test source mismatch: {split}/{r['instance_id']}")
    return dict(host=args.host,release_sha=release_head(),config_sha256=sha(FREEZE/"config.json"),checked_weights=checked,
                weights_index_sha256=sha(FREEZE/"weights.json"),dataset_index_sha256=dataset_sha,native={name:native[name]["commit"] for name in sources},
                manifest_sha256={s:sha(FREEZE/f"instances-{s}.json") for s in ("test1","test2")})

def interpreter(spec,args,source,uuid):
    env={**os.environ, "CUDA_VISIBLE_DEVICES":uuid,"CUDA_DEVICE_ORDER":"PCI_BUS_ID","PYTHONHASHSEED":"1234","PYTHONDONTWRITEBYTECODE":"1",
         "PYTHONUNBUFFERED":"1","EVB_DEPS":str(args.deps),"EVRPTWD_READER":str(args.deps/"learning/EVRPTW-D-HF"),
         "EVB_RELEASE":str(args.data_root),"EVB_HISTORICAL_SOURCE":str(source),"OMP_DYNAMIC":"FALSE"}
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","RAYON_NUM_THREADS","ARROW_IO_THREADS","OMP_THREAD_LIMIT"):
        env[key]="1"
    if spec["family"]=="cv":
        env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    if spec["runtime"]=="maojie":
        py=args.ev_python
        paths=[source]
    else:
        py=args.env_root/"native-gpu27/bin/python"
        overlay=args.deps/"learning/routefinder" if spec["runtime"]=="rf" else args.env_root/"road-packages"
        paths=[overlay,args.env_root/"native-gpu27-deps",source]
    env["PYTHONPATH"]=os.pathsep.join(map(str,paths))
    return str(py),env

def slot_run(slot,index,args,cfg,head):
    gpu=args.gpus[index]
    uuid=subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    with open(f"/tmp/evb-reserve-{uuid}.lock","a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        busy=subprocess.check_output(["nvidia-smi","-i",uuid,"--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
        if busy:
            raise RuntimeError(f"GPU {gpu} {uuid} already has compute processes: {busy}")
        for task in slot:
            job=task["job"]
            spec=cfg["jobs"][job]
            with tempfile.TemporaryDirectory(prefix="evb-cus100-source-") as temp:
                source=Path(temp)
                archive=subprocess.check_output(["git","archive",spec["revision"]],cwd=ROOT)
                with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
                    tf.extractall(source,filter="data")
                (source/".deps").symlink_to(args.deps,target_is_directory=True)
                py,env=interpreter(spec,args,source,uuid)
                cmd=[py,"-B","-u",str(TOOLS/"worker.py"),"--job",job,"--splits",*task["splits"],"--release-sha",head,"--host",args.host,
                     "--data-root",str(args.data_root),"--weights-root",str(args.weights_root),"--out",str(args.out),"--gpu",str(gpu)]
                label=f"{job}-{'-'.join(task['splits'])}-gpu{gpu}"
                logdir=args.out/"logs"
                logdir.mkdir(parents=True,exist_ok=True)
                atomic(logdir/(label+".json"),dict(command=cmd,gpu_uuid=uuid,adapter_revision=spec["revision"],release_sha=head,
                      pythonpath=env["PYTHONPATH"],deps=str(args.deps),interpreter=py,working_source="temporary git archive of adapter_revision"))
                print(f"START {args.host} slot {index+1} GPU {gpu} {job} {task['splits']}",flush=True)
                with (logdir/(label+".log")).open("a") as log:
                    print(shlex.join(cmd),file=log,flush=True)
                    subprocess.run(cmd,env=env,cwd=source,stdout=log,stderr=subprocess.STDOUT,check=True)
                print(f"DONE {job} {task['splits']}",flush=True)

def main():
    cfg=read(FREEZE/"config.json")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["verify","run"])
    ap.add_argument("--host",choices=list(cfg["hosts"]),required=True)
    ap.add_argument("--gpus",type=int,nargs=3,default=[1,2,3])
    for key in ("data-root","weights-root","deps","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--env-root",type=Path,default=ROOT.parent/"cus100-resource-env")
    ap.add_argument("--ev-python",type=Path,default=Path("/home/npg/miniconda3/envs/maojie/bin/python"))
    args=ap.parse_args()
    for key in ("data_root","weights_root","deps","out","env_root"):
        setattr(args,key,getattr(args,key).expanduser().resolve())
    args.ev_python=args.ev_python.expanduser().absolute()
    if len(set(args.gpus))!=3:
        ap.error("choose three distinct GPU indices")
    receipt=verify(args,cfg)
    atomic(args.out/"provenance"/"release.json",receipt)
    print(f"Verified {len(receipt['checked_weights'])} best checkpoints and 1000 test inputs at {receipt['release_sha']}",flush=True)
    if args.action=="run":
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(slot_run,slot,i,args,cfg,receipt["release_sha"]) for i,slot in enumerate(cfg["hosts"][args.host])]
            for f in futures:
                f.result()

if __name__=="__main__":
    main()

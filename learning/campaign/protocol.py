"""Shared data and protocol for the Cus500 probe and Cus100 training campaign."""
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/campaign-v1"
DATA = Path(os.environ.get("EVB_RELEASE", ROOT.parent / "EVRPTW-D-HF-public-release-v2"))
SEED = 1234
VAL_SEED = 5678
BASE = "ba8c62a51e1d772133a9c9f4fcebc9a415c78594"
GPU = {"A":"GPU-2b152219-8d5f-2a1c-c230-df45655d433a",
       "B":"GPU-1bd5dcf4-92cf-fc56-28f8-5b10c52af9e5",
       "C":"GPU-90987749-43d4-9e85-7ac5-1ab6e4586554"}
SIZES = {"pomo-cvrp":(64,1),"rf-cvrp":(128,2),"rf-vrptw":(128,2),
         "rrnco-cvrp":(16,4),"rrnco-vrptw":(16,4),"rrnco-radar-cvrp":(32,2),
         "rrnco-radar-vrptw":(32,2),"matnet-radar-cvrp":(32,2),
         "lin-evrptw":(32,1),"chen-evrptw":(32,1),"terran-evrptw":(16,1)}

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def sync_directory(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def atomic(path, contents):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(contents)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)
    sync_directory(path.parent)

def dump(path, obj):
    atomic(path, (json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode())

def read(path):
    return json.loads(Path(path).read_text())

def family(job):
    return "ev" if job.endswith("evrptw") else "pr" if job.startswith(("pomo-","rf-")) else "road"

def epochs(job):
    return 100 if family(job)=="ev" else 30

def validations(job):
    if epochs(job)==30:
        return list(range(0,31,2))
    return [*range(1,11),*range(12,101,2)]

def permutation(count, epoch):
    # Python's isolated RNG never consumes policy or validation randomness.
    out=list(range(count))
    random.Random(f"evb-v1/{SEED}/{epoch}").shuffle(out)
    return out

def rows(split, manifest):
    return [{**r,"path":str(DATA/r["relative_path"])} for r in manifest[split]]

def make_manifests():
    import pyarrow.parquet as pq
    OUT.mkdir(parents=True,exist_ok=True)
    base={"dataset":str(DATA),"index_sha256":digest(DATA/"index.parquet"),"base":BASE}
    for n, splits in [(500,["train"]),(100,["train","val"])]:
        data=pq.read_table(DATA/"index.parquet",filters=[("n","=",n),("split","in",splits)]).to_pylist()
        cities=sorted({r["city"] for r in data})
        assert len(cities)==10
        meta={**base,"cities":cities,"seed":SEED,"val_seed":VAL_SEED}
        for split in splits:
            selected=[r for r in data if r["split"]==split]
            groups={city:sorted((r for r in selected if r["city"]==city),key=lambda r:
                hashlib.sha256(("evb-campaign-v1/"+r["instance_id"]).encode()).digest()) for city in cities}
            count=8 if n==500 else 1000 if split=="train" else 30
            if n==100:
                assert all(len(g)==count for g in groups.values())
            raw=[groups[c][i] for i in range(count) for c in cities]
            entries=[]
            for r in raw:
                path=DATA/r["path"]
                if digest(path)!=r["sha256"]:
                    raise ValueError(f"published sha256 mismatch: {path}")
                entries.append(dict(instance_id=r["instance_id"],city=r["city"],path=str(path),relative_path=r["path"],
                    sha256=r["sha256"],solver_input_sha256=r["solver_input_sha256"],n=n,split=split))
            assert len(set(r["instance_id"] for r in entries))==len(entries)
            meta[split]=entries
        if n==100:
            assert not ({r["instance_id"] for r in meta["train"]}&{r["instance_id"] for r in meta["val"]})
        target=OUT/f"cus{n}-manifest.json"
        if target.exists() and read(target)!=meta:
            raise RuntimeError(f"manifest changed: {target}")
        dump(target,meta)
        print(target,len(meta["train"]),len(meta.get("val",[])),digest(target),flush=True)

if __name__=="__main__":
    make_manifests()

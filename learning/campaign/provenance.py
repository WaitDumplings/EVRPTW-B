"""Freeze reproducible code, native repos, model artifacts and datasets for this run."""
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from .protocol import OUT, ROOT, DATA, SEED, VAL_SEED, GPU, BASE, SIZES, epochs, validations, digest, read, dump

def git(*args, cwd=ROOT):
    return subprocess.check_output(["git",*args],cwd=cwd,text=True).strip()

def weights():
    dep=ROOT/".deps/learning"
    paths={"pomo-cvrp":dep/"POMO/NEW_py_ver/CVRP/POMO/result/saved_CVRP100_model/checkpoint-30500.pt"}
    paths.update({f"rf-{v}":dep/"checkpoints/routefinder/100/rf-transformer.ckpt" for v in ("cvrp","vrptw")})
    for v,e in [("cvrp","rcvrp"),("vrptw","rcvrptw")]:
        paths["rrnco-"+v]=dep/f"checkpoints/rrnco/{e}/epoch_199.ckpt"
        paths["rrnco-radar-"+v]=dep/f"RADAR/RRNCO_radar/checkpoints/radar/{e}/epoch_199.ckpt"
    paths["matnet-radar-cvrp"]=dep/"RADAR/Matnet_radar/acvrp/result/radar_official_checkpoint/checkpoint-2100.pt"
    with (ROOT/"outputs/cus100-2080ti/inference.csv").open() as f:
        verified={r["model"]+"-"+r["view"]:r["checkpoint_sha256"] for r in csv.DictReader(f)}
    result={}
    for key,path in paths.items():
        h=digest(path)
        assert verified[key]==h,(key,h,verified[key])
        result[key]=dict(file=str(path.relative_to(ROOT)),sha256=h)
    return result

def freeze():
    dest=OUT/"provenance"
    dest.mkdir(exist_ok=True)
    commit=git("rev-parse","HEAD")
    if git("status","--porcelain","--","learning"):
        raise RuntimeError("uncommitted training source")
    subprocess.run(["git","merge-base","--is-ancestor",BASE,commit],cwd=ROOT,check=True)
    native=read(ROOT/"outputs/cus100-2080ti/environment/sources.json")
    for name,source in native.items():
        path=ROOT/".deps/learning"/name
        assert git("rev-parse","HEAD",cwd=path)==source["commit"]
        assert not git("status","--porcelain","--untracked-files=no",cwd=path)
    wc=weights()
    contract=dict(upstream=f"git@github.com:WaitDumplings/EVRPTW-B.git",base=BASE,initial_code=commit,gpus=GPU,
        manifest_sha256=digest(OUT/"cus100-manifest.json"),cus500_manifest_sha256=digest(OUT/"cus500-manifest.json"),
        dataset_index_sha256=digest(DATA/"index.parquet"),train_seed=SEED,val_seed=VAL_SEED,
        training_order="Python Random('evb-v1/1234/'+str(epoch)).shuffle(index-list); exact no-replacement",
        validation_order="manifest fixed; reset seed to 5678+i for validation entry i, restore training RNG",
        native=native,weights=wc,
        jobs={k:dict(epoch_budget=epochs(k),validation_epochs=validations(k),microbatch=v[0],accum=v[1]) for k,v in SIZES.items()},
        selection="max feasible on all 300; minimum mean metres on intersection of all tied eligible checkpoints; then earliest epoch; Chen epoch >50")
    if (OUT/"launch.json").exists():
        old=read(OUT/"launch.json")
        for k in ("manifest_sha256","cus500_manifest_sha256","dataset_index_sha256","native","weights","jobs","train_seed","val_seed"):
            if contract[k]!=old[k]: raise RuntimeError(f"run contract changed: {k}")
    else:
        contract["protocol_id"]=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
        dump(OUT/"launch.json",contract)
    patch=dest/(commit+".patch")
    with patch.open("wb") as f:
        subprocess.run(["git","diff","--binary",BASE,commit,"--","learning"],cwd=ROOT,stdout=f,check=True)
    bundle=dest/(commit+".bundle")
    if not bundle.exists():
        subprocess.run(["git","bundle","create",str(bundle),"HEAD","^"+BASE],cwd=ROOT,check=True)
    dump(dest/"current.json",dict(commit=commit,base=BASE,patch_sha256=digest(patch),bundle_sha256=digest(bundle),
           host=platform.node(),time_utc=subprocess.check_output(["date","-u","+%FT%TZ"],text=True).strip()))
    dump(dest/"weights.json",wc)
    print(commit, len(wc),"weights verified")
if __name__=="__main__": freeze()

"""Published Cus100 scratch protocol, shared by the training workers and launcher."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess

from learning.campaign.protocol import ROOT, digest, read

TAG = "cus100-scratch-1k-v2"
FREEZE = ROOT / "releases" / TAG
CONFIG = FREEZE / "config.json"
TASKS = read(CONFIG)["jobs"]
HOSTS = {"NPG6": ["chen-evrptw", "pomo-cvrp", "rf-vrptw", "rf-cvrp"],
         "NPG5": ["rrnco-cvrp", "rrnco-vrptw", "lin-evrptw"],
         "NPG1": ["rrnco-radar-cvrp", "rrnco-radar-vrptw", "matnet-radar-cvrp"],
         "A6000": ["terran-evrptw"]}

def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def release_sha():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    head = git("rev-parse", "HEAD")
    if head != git("rev-parse", "refs/tags/" + TAG) or git("status", "--porcelain"):
        raise RuntimeError(f"expected a clean {TAG} checkout, with results outside the repository")
    return head

def manifests(data_root, verify_files=False):
    conf = read(CONFIG)
    packed = ROOT / conf["manifest"]
    if digest(packed) != conf["manifest_sha256"] or digest(data_root / "index.parquet") != conf["dataset_index_sha256"]:
        raise ValueError("frozen manifest or public data index hash differs")
    with gzip.open(packed, "rt") as f:
        doc = json.load(f)
    seen = set()
    for split, per_city in (("train", 1000), ("val", 30)):
        items = doc[split]
        counts = Counter(r["city"] for r in items)
        if len(counts) != 10 or set(counts.values()) != {per_city}:
            raise ValueError(f"invalid frozen {split} city counts")
        for r in items:
            if r["n"] != 100 or r["split"] != split or r["instance_id"] in seen:
                raise ValueError(f"invalid Cus100 instance {r}")
            seen.add(r["instance_id"])
            path = data_root / r["relative_path"]
            r["path"] = str(path)
            if verify_files and digest(path) != r["sha256"]:
                raise ValueError(f"dataset bytes differ for {path}")
    return doc

def verify_native(deps):
    index = read(FREEZE / "native-source-index.json")
    for name, source in index["sources"].items():
        for filename, expected in source["files"].items():
            if digest(deps / "learning" / name / filename) != expected:
                raise ValueError(f"native dependency hash differs: {name}/{filename}")
    return {k:v["commit"] for k,v in index["sources"].items()}

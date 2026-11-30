"""Freeze ten-city public Cus100 train probes and validation IDs before model execution."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "EVRPTW-D-HF-public-release-v2"
OUT = ROOT / "outputs/cus100-2080ti/manifest.json"
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def main():
    table = pq.read_table(DATA / "index.parquet", filters=[("n","=",100), ("split","in",["train","val"])])
    groups = defaultdict(list)
    for record in table.to_pylist():
        groups[record["split"],record["city"]].append(record)
    cities = sorted(city for split,city in groups if split == "val")
    assert len(cities) == 10 and all(len(groups['val',city]) == 30 and len(groups['train',city]) == 1000 for city in cities)
    manifest = dict(dataset=str(DATA), index_sha256=digest(DATA/"index.parquet"), cities=cities,
                    total_train=10000,total_val=300, selection="Round-robin across cities, within city ascending SHA256('evb-cus100-resources-v1/' + instance_id).")
    for split, take in (("train",10),("val",1)):
        queues = {city: sorted(groups[split,city],key=lambda r: sha256(("evb-cus100-resources-v1/"+r["instance_id"]).encode()).digest()) for city in cities}
        selection=[]
        for k in range(take):
            for city in cities:
                r=queues[city][k]
                path=DATA/r["path"]
                assert digest(path) == r["sha256"]
                selection.append(dict(city=city,instance_id=r["instance_id"],path=str(path),sha256=r["sha256"],solver_input_sha256=r["solver_input_sha256"],n=100,split=split))
        manifest[split]=selection
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(manifest,indent=2)+"\n")
    print(OUT, len(manifest['train']), len(manifest['val']), digest(OUT))

if __name__ == "__main__":
    main()

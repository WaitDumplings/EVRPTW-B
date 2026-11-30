"""Preflight the compulsory source-customer starts on every released Cus100 split entry."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from runtime import load_view,write_json

def main():
    out=ROOT/"outputs/campaign-v1/provenance/pr-forced-starts.json"
    data=json.loads((ROOT/"outputs/campaign-v1/cus100-manifest.json").read_text())
    result={}
    for split in ("train","val"):
        exceptions=[]
        worst_due=worst_end=float("inf")
        for row in data[split]:
            task=load_view(Path(row["path"]),"vrptw")
            vehicle=json.loads(task.info["vehicle_json"])
            start,end=vehicle["operating_window_s"]
            travel=task.matrices["shortest_distance_time_s"]
            nodes=task.nodes
            begin=np.maximum(start+travel[0,1:],nodes["ready_s"].to_numpy()[1:])
            due_margin=nodes["due_s"].to_numpy()[1:]-begin
            end_margin=end-(begin+nodes["service_s"].to_numpy()[1:]+travel[1:,0])
            valid=(due_margin>=-1e-8)&(end_margin>=-1e-8)&(nodes["demand_cm3"].to_numpy()[1:]<=vehicle["cargo_capacity_cm3"]+1e-6)
            if not valid.all():
                exceptions.append(dict(id=row["instance_id"],nodes=(np.flatnonzero(~valid)+1).tolist()))
            worst_due=min(worst_due,float(due_margin.min()))
            worst_end=min(worst_end,float(end_margin.min()))
        result[split]=dict(instances=len(data[split]),exceptions=exceptions,minimum_due_margin_s=worst_due,
                           minimum_return_margin_s=worst_end)
        write_json(out,result)
    print({s:(v["instances"],len(v["exceptions"])) for s,v in result.items()})

if __name__=="__main__":
    main()

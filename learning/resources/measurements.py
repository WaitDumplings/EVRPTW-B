"""Combine the original GPU receipts. Every row links back to its measurement file."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/cus100-2080ti"

def read(path):
    return json.loads(path.read_text())

def csv_table(path, rows):
    fields = list(dict.fromkeys(key for r in rows for key in r))
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def train_row(model, view, mode, source, b, a, precision, status, times, allocated, reserved, samples, extra=None):
    t = [float(x) for x in times]
    r = dict(model=model,view=view,mode=mode,microbatch=b,accumulation=a,effective_batch=b*a,
             precision=precision,status=status,measured_updates=len(t),raw_instances=samples,
             seconds_per_update=mean(t) if t else None,fastest_update_s=min(t,default=None),
             slowest_update_s=max(t,default=None),instances_s=samples/sum(t) if t and status=="ok" else None,
             peak_allocated_mib=max(allocated,default=None),peak_reserved_mib=max(reserved,default=None),
             receipt=str(source.relative_to(OUT)))
    r.update(extra or {})
    r["optimizer_steps_per_update"] = r.get("optimizer_steps_per_update") or 1
    r["cycle_raw_instances"] = b*a
    r["seconds_per_cycle"] = r["seconds_per_update"]
    r["amortized_seconds_per_optimizer_step"] = mean(t)/r["optimizer_steps_per_update"] if t else None
    return r

def main():
    train, val = [], []
    manifest=read(OUT/"manifest.json")
    val_ids=[r["instance_id"] for r in manifest["val"]]
    for p in sorted((OUT/"pr").glob("*.json")):
        d=read(p)
        if not isinstance(d,dict) or "train" not in d or "model" not in d or p.name.startswith("persistent-"):
            continue
        m,v=d["model"],d["view"]
        for x in d["train"]:
            updates=x["updates"]
            train.append(train_row(m,v,"fine-tune",p,x["microbatch"],x["accumulation"],d["config"]["training_precision"],
                        x["status"],[r["e2e_s"] for r in updates],[r["peak_allocated_mib"] for r in updates],
                        [r["peak_reserved_mib"] for r in updates],len(updates)*x["effective_batch"],{"error":x.get("error")}))
        if not d["val"]:
            continue
        batches=d["val"]
        cases=[x for r in batches for x in r["cases"]]
        assert [x["instance_id"] for x in cases]==val_ids
        val.append(dict(model=m,view=v,attempts=len(cases),valid=sum(x["feasible"] for x in cases),candidate_count=cases[0]["candidates"],
                  feasible_candidates=sum(x["feasible_candidates"] for x in cases),total_candidates=sum(x["candidates"] for x in cases),
                  sum_km=sum(x["replay"]["distance_m"] for x in cases if x["feasible"])/1000,
                  sync_model_s=sum(x["model_sync_s"] for x in batches),total_s=sum(x["e2e_s"] for x in batches),
                  allocated_mib=max(x["peak_allocated_mib"] for x in batches),reserved_mib=max(x["peak_reserved_mib"] for x in batches),
                  load_s=d["load_s"],decode="greedy, D8 x 100",checkpoint_sha256=d["checkpoint_sha256"],receipt=str(p.relative_to(OUT))))
    for p in sorted((OUT/"road").glob("*.json")):
        d=read(p)
        if not isinstance(d,dict) or not d.get("model"):
            continue
        m,v=d["model"],d["view"]
        if "--diagnose" in d.get("command",[]) or "--compare-logits" in d.get("command",[]):
            continue
        for x in d.get("training",[]):
            u=x["timed"]
            prec="FP32" if m=="matnet-radar" or "--fp32-train" in d['command'] or "fp32" in p.stem else "FP16 mixed"
            train.append(train_row(m,v,"fine-tune",p,x["microbatch"],x["accumulation"],prec,x["status"],
                         [i["seconds"]+i["replay_seconds"] for i in u],[i["peak_allocated_mib"] for i in u],
                         [i["peak_reserved_mib"] for i in u],sum(i["instances"] for i in u),{"error":x.get("error")}))
        suffix = "-official-b1.json" if m != "matnet-radar" and (m, v) != ("rrnco","vrptw") else "-val-b1.json"
        if p.name != m+"-"+v+suffix:
            continue
        assert m=="matnet-radar" or d.get("augmentation_order")=="native reset then dihedral8"
        batches=d["validation"]
        cases=[x for r in batches for x in r["instances_detail"]]
        assert [x["instance_id"] for x in cases]==val_ids
        assert all(x["native_winner_feasible"] and abs(x["native_winner_m"]-x["selected"]["distance_m"])<0.1 for x in cases)
        val.append(dict(model=m,view=v,attempts=len(cases),valid=sum(bool(x["selected"]) for x in cases),
                  candidate_count=cases[0]["candidate_count"],feasible_candidates=sum(x["feasible_candidates"] for x in cases),
                  total_candidates=sum(x["candidate_count"] for x in cases),
                  sum_km=sum(x["selected"]["distance_m"] for x in cases if x["selected"])/1000,
                  sync_model_s=sum(x["rollout_seconds"] for x in batches),total_s=sum(x["seconds"]+x["replay_seconds"] for x in batches),
                  allocated_mib=max(x["peak_allocated_mib"] for x in batches),reserved_mib=max(x["peak_reserved_mib"] for x in batches),
                  load_s=d["load_s"],decode=("greedy, 1 x 100" if m=="matnet-radar" else "greedy, D8 x "+str(cases[0]["candidate_count"]//8)),
                  checkpoint_sha256=d["checkpoint_sha256"],receipt=str(p.relative_to(OUT))))
    for p in sorted((OUT/"ev/public-distance").glob("*-train-b*-cuda.json")):
        d=read(p)
        for stage in sorted(set(i["stage"] for i in d["trainer_rows"])):
            u=[x for x in d["trainer_rows"] if not x["warmup"] and x["stage"]==stage]
            cases=[x for r in u for x in r['cases']]
            b=d["args"]["batch"]
            status="ok" if d['status']=="complete" and u and all(r["optimizer_steps"] and
                      all(q["grad_norm_after_clipping"]>0 and q["first_parameter_max_delta"]>0 for q in r["optimizer_steps"]) for r in u) else d["status"]
            train.append(train_row(d["args"]["model"],"evrptw",stage,p,b,1,"FP32",status,
                      [r["seconds"] for r in u],[r["peak_allocated_bytes"]/2**20 for r in u],
                      [r["peak_reserved_bytes"]/2**20 for r in u],sum(r['instances'] for r in u),
                      {"effective_batch":b//min(b,d["args"].get("ppo_minibatches",1)) if d["args"]["model"]=="terran" else b,
                       "hard_replay_valid":sum(x["replay"]["valid"] for x in cases),
                       "horizon_exhausted_candidates":sum(x["horizon_exhausted"] for x in cases),
                       "optimizer_steps_per_update":len(u[0]['optimizer_steps']) if u else None,"error":d.get("error")}))
    # The throughput columns use only timed updates. Expose warmup peaks separately for headroom decisions.
    docs={}
    for r in train:
        path=OUT/r["receipt"]
        if path not in docs:
            docs[path]=read(path)
        d=docs[path]
        if r["receipt"].startswith("pr/"):
            point=next(x for x in d["train"] if x["microbatch"]==r["microbatch"] and x["accumulation"]==r["accumulation"])
            warm=point.get("warm",{})
            reserve=warm.get("peak_reserved_mib",0)
            alloc=warm.get("peak_allocated_mib",0)
        elif r["receipt"].startswith("road/"):
            point=next(x for x in d["training"] if x["microbatch"]==r["microbatch"] and x["accumulation"]==r["accumulation"])
            warm=point.get("warmup",{})
            reserve=warm.get("peak_reserved_mib",0)
            alloc=warm.get("peak_allocated_mib",0)
        else:
            warm=next((x for x in d["trainer_rows"] if x["warmup"] and x["stage"]==r["mode"]),{})
            reserve=warm.get("peak_reserved_bytes",0)/2**20
            alloc=warm.get("peak_allocated_bytes",0)/2**20
        r["whole_probe_reserved_mib"]=max(x for x in (r["peak_reserved_mib"],reserve) if x is not None)
        r["whole_probe_allocated_mib"]=max(x for x in (r["peak_allocated_mib"],alloc) if x is not None)
    assert len(val)==8
    for r in val:
        r['mean_km']=r['sum_km']/r['valid'] if r['valid'] else None
        r['estimate_val300_s']=30*r['total_s']
    csv_table(OUT/"batch-sweep.csv",train)
    csv_table(OUT/"inference.csv",val)
    return train,val

if __name__=="__main__":
    t,v=main()
    print(len(t),"training sweep points,",len(v),"ten-city validation rows")

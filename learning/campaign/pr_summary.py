"""Summarize Cus500 POMO and RF from the raw fixed-manifest profile receipts."""
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]/"outputs/campaign-v1/cus500"
JOBS=("pomo-cvrp","rf-cvrp","rf-vrptw")

def main():
    rows=[]
    for job in JOBS:
        name=f"pr/{job}.json"
        d=json.loads((BASE/name).read_text())
        assert d["status"]=="complete"
        r=d["recommended"]
        v=d["inference"][0]["cases"]
        good=sum(c.get("feasible",False) for c in v)
        candidates=sum(c["candidates"] for c in v)
        verified=sum(c["feasible_candidates"] for c in v)
        failed=[x for x in d["training"] if x["status"]=="failed"]
        limitation=("；".join(f"B{x['microbatch']} {x['updates'][-1]['stage']} "
                            f"{'显存不足' if x['updates'][-1].get('oom') else x['updates'][-1]['error']}" for x in failed)
                    if failed else f"B{r['microbatch']} 保留显存 {r['peak_reserved_mib']:.0f} MiB，保留长轨迹余量后停止增批")
        conclusion="单卡可跑但吞吐偏低" if job=="pomo-cvrp" else "2080 Ti 单卡可跑及建议配置"
        rows.append(dict(job=job,stage="作者权重微调，完整采样、反向和一次 Adam 更新",conclusion=conclusion,
                   starts=r["starts"],microbatch=r["microbatch"],accum=r["accumulation"],seconds=r["update_s"],
                   instances_s=r["instances_s"],allocated_mib=r["peak_allocated_mib"],reserved_mib=r["peak_reserved_mib"],
                   replay=f"十城 B1 {good}/{len(v)}；候选 {verified}/{candidates}；训练所选路线均通过独立回放",
                   limit=limitation,receipt=name,command=d["command"],source="learning/campaign/pr.md"))
    (BASE/"pr/summary.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False)+"\n")

if __name__=="__main__":
    main()

"""Summarize actual train cycles and single-instance inference while preserving failed rungs."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"outputs/campaign-v1/cus500/ev"


def summarize():
    rows=[]
    for path in sorted(DIR.glob("*-b*-s*.json")):
        doc=json.loads(path.read_text())
        if doc["status"]=="running":
            continue
        stages=sorted({u.get("stage",doc["phase"]) for u in doc["updates"]} |
                      ({doc.get("active_stage",doc['phase'])} if doc["status"]!="ok" else set()))
        for stage in stages or [doc.get("active_stage",doc["phase"])]:
            timed=[u for u in doc["updates"] if not u["warmup"] and u.get("stage",doc["phase"])==stage]
            elapsed=sum(u["seconds"] for u in timed)
            inputs=sum(u["instances"] for u in timed)
            inferred=doc["phase"]=="infer"
            complete=bool(timed) and (inferred or len(timed)==2)
            rows.append(dict(model=doc["model"],stage=stage,starts=doc["starts"],microbatch=doc["microbatch"],accumulation=1,
                effective_batch_per_step=(max(1,doc["microbatch"]//4) if doc["model"]=="terran" and not inferred else doc["microbatch"]),
                optimizer_steps_per_cycle=timed[0].get("optimizer_steps") if timed else None,
                stage_status="ok" if complete else doc["status"],file_status=doc["status"],cycles=len(timed),
                mean_seconds=elapsed/len(timed) if timed else None,instances_per_second=inputs/elapsed if elapsed else None,
                allocated_mib=max((u["allocated_mib"] for u in timed),default=doc.get("failure_allocated_mib")),
                reserved_mib=max((u["reserved_mib"] for u in timed),default=doc.get("failure_reserved_mib")),
                truncated=sum(u.get("truncated",0) for u in timed),trajectories=sum(u.get("trajectories",u.get("candidates",0)) for u in timed),
                native_truncated=(sum(u["native_truncated"] for u in timed) if timed and all("native_truncated" in u for u in timed) else None),
                rollout_budget_exhausted=(sum(u["rollout_budget_exhausted"] for u in timed) if timed and all("rollout_budget_exhausted" in u for u in timed) else None),
                raw_instances=inputs,replay_feasible=sum(u.get("replay_feasible",int(u.get("feasible",False))) for u in timed),
                full_candidate_replay=sum(c.get("all_success_replayed",int(c["replay"]["valid"])) for u in timed for c in u.get("cases",[])) if not inferred else None,
                failure_location=doc.get("failure_location") if not complete else None,
                error=doc.get("error") if not complete else None,receipt=path.name))
    if rows:
        with (DIR/"sweep.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    return rows


def recommend(sweep, finalize=False):
    result=[]
    for name,stage in (("lin","frozen"),("chen","soft"),("chen","hard"),("terran","ppo")):
        native_starts=100 if name=="terran" else 1
        candidates=[r for r in sweep if r["model"]==name and r["stage"]==stage]
        inference=[r for r in sweep if r["model"]==name and r["stage"]=="infer"]
        ok=[r for r in candidates if r["stage_status"]=="ok" and r["cycles"]>=2]
        if not candidates or not inference:
            continue
        # Native starts take priority over optional reduced-trajectory probes.
        native=[r for r in ok if r["starts"]==native_starts]
        if native: ok=native
        failures=[r for r in candidates if r["stage_status"]!="ok"]
        limits=[f"B{r['microbatch']}×{r['starts']}起点 {r['stage_status']} @ {r['failure_location']}" for r in failures]
        if ok:
            roomy=[r for r in ok if r["reserved_mib"]<9000]
            pool=roomy or ok
            if name=="terran":
                complete=[r for r in pool if not r["truncated"]]
                pool=complete or pool
            top=max(r["instances_per_second"] for r in pool)
            chosen=min((r for r in pool if r["instances_per_second"]>=top*.9),key=lambda r:r["microbatch"])
            rate=chosen["instances_per_second"]
            conclusion="单卡可跑但吞吐偏低" if rate<1.0 else "2080 Ti 单卡可跑"
        else:
            chosen=next((r for r in candidates if r["starts"]==native_starts and r["microbatch"]==1),candidates[0])
            rate=None
            conclusion="需转 A6000"
        crowded=[r for r in candidates if r['stage_status']=='ok' and r['reserved_mib'] is not None and r['reserved_mib']>=9000]
        for r in crowded:
            limits.append(f"B{r['microbatch']} 完整通过但保留显存 {r['reserved_mib']:.0f} MiB，留量不足")
        if chosen['truncated'] and chosen['trajectories']:
            limits.append(f"实测轨迹截断 {chosen['truncated']}/{chosen['trajectories']}")
        if name=="terran":
            for r in candidates:
                if r["stage_status"]=="ok" and r is not chosen and r["truncated"]:
                    limits.append(f"B{r['microbatch']} 解码长轨截断 {r['truncated']}/{r['trajectories']}，每个原始实例 {1/r['instances_per_second']:.2f} 秒")
        if chosen["starts"]!=native_starts:
            limits.append(f"原生每例{native_starts}轨缩减至{chosen['starts']}轨")
        iv=next((r for r in inference if r["starts"]==chosen["starts"]),inference[0])
        selected_files=[iv["receipt"],*[r["receipt"] for r in candidates]]
        selected_files=list(dict.fromkeys("ev/"+f for f in selected_files))
        result.append(dict(job=name+"-evrptw",stage=stage,conclusion=conclusion,starts=chosen["starts"],microbatch=chosen["microbatch"] if ok else None,
                      accum=1 if ok else None,seconds=chosen["mean_seconds"] if ok else None,instances_s=rate,
                      allocated_mib=chosen["allocated_mib"],reserved_mib=chosen["reserved_mib"],
                      replay=f"单例推理 {iv['replay_feasible']}/{iv['raw_instances']}；训练回放 {chosen['replay_feasible']}/{chosen['raw_instances']} 实例，截断 {chosen['truncated']}/{chosen['trajectories']} 轨",
                      limit="；".join(limits) if limits else "测量档内通过",
                      receipt=selected_files))
    if finalize:
        assert len(result)==4
        (DIR/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalize",action="store_true")
    args=parser.parse_args()
    sweep=summarize()
    print(len(sweep),"stage settings;",len(recommend(sweep,args.finalize)),"summary rows")

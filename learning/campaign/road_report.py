"""Summarize real Cus500 road probe receipts with original and reduced starts kept distinct."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/campaign-v1/cus500/road"
JOBS=("rrnco-cvrp","rrnco-vrptw","rrnco-radar-cvrp","rrnco-radar-vrptw","matnet-radar-cvrp")

def read(p):
    return json.loads(p.read_text())

def summary():
    result=[]
    points=[]
    for job in JOBS:
        if not (OUT/f"{job}-ladder.json").exists():
            raise ValueError(f"unfinished ladder {job}")
        modes=[]
        for p in sorted(OUT.glob(job+"-*.json")):
            d=read(p)
            if d.get("job")!=job or d.get("mode") not in ("train","infer","infer-serial"):
                continue
            if not d.get("status"):
                raise ValueError(f"incomplete {p}")
            b=d["microbatch"]
            drow=dict(job=job,mode=d["mode"],starts=d["starts"],batch=b,accumulation=d["accumulation"],
                      native_starts=d["native_starts"],amp_scale=d.get("amp_scale",.5),fp32_train=d.get("fp32_train",False),status=d["status"],receipt=p.name)
            if d["mode"]=="train":
                updates=d["updates"]
                timed=[r for r in updates if not r["warmup"]]
                drow.update(timed_updates=len(timed),train_attempted=sum(len(r["instance_ids"]) for r in timed),
                            training_route_replays_valid=sum(r["feasible"] for r in timed))
                if timed:
                    seconds=sum(r["wall_s"] for r in timed)
                    drow.update(full_update_s=seconds/len(timed),instances_s=b*len(timed)/seconds,
                                peak_allocated_mib=max(r["peak_allocated_mib"] for r in updates),
                                peak_reserved_mib=max(r["peak_reserved_mib"] for r in updates),
                                max_reward_error_m=max(r["max_reward_error_m"] for r in updates))
            elif d["status"]=="ok":
                r=d["result"]
                drow.update(candidates=r["candidates"],feasible_candidates=r["feasible_candidates"],road_m=r["distance_m"],
                        end_to_end_s=d["wall_s"],model_s=r["decode_s"],replay_s=r["replay_s"],feasible=r["feasible"],
                        peak_allocated_mib=r["peak_allocated_mib"],peak_reserved_mib=r["peak_reserved_mib"],
                        max_reward_error_m=r["raw_reward_max_error_m"])
            if d["status"]=="failed":
                trace=d["traceback"]
                where=d["stage"]
                if "def _get_reward" in trace or "in _get_reward" in trace:
                    where="end of decoding, native route reward gather"
                elif "loss_mean.backward()" in trace or ".backward()" in trace:
                    where="backward"
                drow.update(failure_stage=where,error=d["error"],peak_allocated_mib=d["failure_peak_allocated_mib"],
                            peak_reserved_mib=d["failure_peak_reserved_mib"],oom=d["oom"])
            modes.append(drow)
        points.extend(modes)
        native=modes[0]["native_starts"]
        successful=[r for r in modes if r["mode"]=="train" and r["status"]=="ok" and r.get("timed_updates")==2]
        native_training=[r for r in successful if r["starts"]==native]
        candidates=native_training or successful
        pool=[r for r in candidates if r["peak_reserved_mib"]<=9000] or candidates
        tr=max(pool,key=lambda r:r["instances_s"],default=None)
        val=next((r for mode in ["infer","infer-serial"] for r in modes if
                   r["mode"]==mode and r["starts"]==native and r["status"]=="ok" and r["feasible"]),None)
        if not val:
            val=max((r for r in modes if r["mode"]=="infer" and r["status"]=="ok" and r["feasible"]),
                    key=lambda r:r["starts"],default=None)
        h=10000/tr["instances_s"]/3600 if tr else None
        result.append(dict(job=job,native_starts=native,training=tr,inference=val,
                           native_training_supported=bool(native_training),train_hours_per_10000=h,
                           conclusion=("需转 A6000" if not tr or not val else
                           "单卡可跑但吞吐偏低" if tr["instances_s"]<1.0 else "2080 Ti 单卡可跑"),
                           settings_note=("full native starts" if native_training else
                                          "reduced starts only; full native training requires more memory or an algorithm-preserving memory reduction"),
                           failures=[dict(mode=r["mode"],starts=r["starts"],batch=r["batch"],stage=r["failure_stage"],
                                          oom=r["oom"],receipt=r["receipt"]) for r in modes if r["status"]=="failed"]))
    (OUT/"detail.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    shared=[]
    for data in result:
        tr,inf=data["training"],data["inference"]
        if tr is None:
            rec=next(p for p in points if p["job"]==data["job"] and p["mode"]=="train")
            shared.append(dict(job=data["job"],stage="微调",conclusion="需转 A6000",starts=rec["starts"],
                        microbatch=1,accum=1,seconds=None,instances_s=None,allocated_mib=rec["peak_allocated_mib"],
                        reserved_mib=rec["peak_reserved_mib"],replay="训练未完成",limit=rec.get("failure_stage"),
                        receipt="road/"+rec["receipt"]))
            continue
        limits=["%s S%s B%s %s" % (f["mode"],f["starts"],f["batch"],f["stage"]) for f in data["failures"]]
        if not data["native_training_supported"]:
            native_fail=next(p for p in points if p["job"]==data["job"] and p["mode"]=="train" and
                              p["starts"]==data["native_starts"] and p["status"]=="failed")
            shared.append(dict(job=data["job"],stage="微调·原生起点",conclusion="需转 A6000",starts=native_fail["starts"],
                        microbatch=native_fail["batch"],accum=1,seconds=None,instances_s=None,
                        allocated_mib=native_fail["peak_allocated_mib"],reserved_mib=native_fail["peak_reserved_mib"],
                        replay="本训练档未完成全部更新；原生起点推理见对应成功回执",
                        limit=("；".join(limits)+("；非有限梯度是数值故障，换 A6000 仍须验证" if any(not f["oom"] for f in data["failures"]) else "")),receipt="road/"+native_fail["receipt"]))
        replay=f"训练优胜 {tr['training_route_replays_valid']}/{tr['train_attempted']}"
        if inf is not None:
            replay+=f"；推理 {inf['feasible_candidates']}/{inf['candidates']} 候选可行"
            if inf["mode"]=="infer-serial":
                replay+="（保留八个原生增广，逐增广解码）"
        shared.append(dict(job=data["job"],stage="微调·"+("原生起点" if data["native_training_supported"] else "减少起点"),
                         conclusion=data["conclusion"],starts=tr["starts"],microbatch=tr["batch"],accum=1,
                         seconds=tr["full_update_s"],instances_s=tr["instances_s"],allocated_mib=tr["peak_allocated_mib"],
                         reserved_mib=tr["peak_reserved_mib"],replay=replay,limit=("；".join(limits)+("；推荐 " + ("FP32" if tr["fp32_train"] else "AMP scale "+str(tr["amp_scale"])) + "；非有限梯度不能直接归因显存" if any(not f["oom"] for f in data["failures"]) else "")) or "测试档均通过",
                         receipt=["road/"+tr["receipt"]]+(["road/"+inf["receipt"]] if inf else [])))
    (OUT/"summary.json").write_text(json.dumps(shared,indent=2,ensure_ascii=False)+"\n")
    with (OUT/"points.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in points for k in r)))
        w.writeheader();w.writerows(points)
    return result

if __name__=="__main__":
    for r in summary():
        print(r["job"],r["conclusion"],r["training"]["starts"] if r["training"] else None,
              r["train_hours_per_10000"],flush=True)

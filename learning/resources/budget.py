"""Produce Cus100 resource tables and independent-task schedules from the saved GPU receipts."""
import csv
import json
import math
from statistics import mean
from pathlib import Path
from collections import defaultdict

from measurements import OUT, csv_table, main as measurements, read

NAMES = {"pomo":"POMO","rf":"RF-TE","rrnco":"RRNCO","rrnco-radar":"RRNCO+RADAR",
         "matnet-radar":"MatNet+RADAR","lin":"Lin","chen":"Chen","terran":"TERRAN"}
MODES = {"fine-tune":"微调","lin":"冻结基线","lin-ema":"EMA 热身","soft":"软阶段","hard":"硬阶段","ppo":"PPO"}
ORDER = [("pomo","cvrp"),("rf","cvrp"),("rrnco","cvrp"),("rrnco-radar","cvrp"),("matnet-radar","cvrp"),
         ("rf","vrptw"),("rrnco","vrptw"),("rrnco-radar","vrptw"),("lin","evrptw"),("chen","evrptw"),("terran","evrptw")]

def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def markdown(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |", "|"+"|".join(["---"]*len(headers))+"|",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])+"\n"

def key(r):
    return ORDER.index((r['model'],r['view']))

def schedule(tasks, n):
    # Branch-and-bound over whole independent jobs. The longest job is a strict lower bound.
    tasks=sorted(tasks,key=lambda t:-t[1])
    bins=[[] for _ in range(n)]
    loads=[0.]*n
    for t in tasks:
        i=min(range(n),key=lambda i:loads[i])
        bins[i].append(t[0]);loads[i]+=t[1]
    best,plan=max(loads),[list(b) for b in bins]
    lower=max(tasks[0][1],sum(t[1] for t in tasks)/n)
    loads=[0.]*n;bins=[[] for _ in range(n)]
    def visit(k):
        nonlocal best,plan
        if best <= lower+1e-9: return
        if k==len(tasks):
            best=max(loads);plan=[list(x) for x in bins];return
        name,d=tasks[k];seen=set()
        for j in sorted(range(n),key=lambda i:loads[i]):
            old=loads[j]
            if old in seen or old+d>=best-1e-9: continue
            seen.add(old);loads[j]=old+d;bins[j].append(name)
            visit(k+1)
            loads[j]=old;bins[j].pop()
    visit(0)
    return dict(cards=n,hours=best,cards_jobs=plan)

def main():
    train, val = measurements()
    selected=[]
    for r in read_csv(OUT/"pr/summary.csv"):
        selected.append(("pr/"+r['receipt'],int(r['microbatch']),int(r['accumulation']),"fine-tune"))
    for r in read(OUT/"road/summary.json"):
        t=r["recommended"]
        if r["model"]=="matnet-radar":
            assert "--native-trainer" in read(OUT/"road"/t["receipt"])["command"], t["receipt"]
        selected.append(("road/"+t['receipt'],t['microbatch'],t['accumulation'],"fine-tune"))
    ev_points=read_csv(OUT/"ev/train.csv")
    val_ev=[r for r in read_csv(OUT/"ev/validation.csv") if r["evaluation"]=="trainval"]
    for m,stage in [("lin","lin-ema"),("lin","lin"),("chen","soft"),("chen","hard"),("terran","ppo")]:
        good=[r for r in ev_points if r["model"]==m and r['stage']==stage and r['clean_projection_allowed']=="True"
              and float(r["peak_reserved_mib"])<9000 and (m!="terran" or r["receipt"].startswith("terran-mb4-chunk64-"))]
        if not good:
            raise ValueError(("no complete public-distance throughput",m,stage))
        best=max(float(r["instances_per_second"]) for r in good)
        # Use the smallest B within 10% of the best clean measured rate, preserving headroom.
        chosen=min((r for r in good if float(r["instances_per_second"])>=.9*best),key=lambda r:int(r["microbatch"]))
        selected.append(("ev/public-distance/"+chosen["receipt"],int(chosen["microbatch"]),1,stage))
    rows=[]
    for src,b,a,stage in selected:
        r=next(x.copy() for x in train if x['receipt']==src and x['microbatch']==b and x['accumulation']==a and x['mode']==stage)
        if not r['instances_s'] or r["status"]!="ok":raise ValueError(("unsuccessful update",src))
        if stage=="fine-tune":
            validation=next(x for x in val if (x['model'],x['view'])==(r['model'],r['view']))
            val_time=validation['estimate_val300_s']
            load=validation['load_s']
        else:
            v=next(x for x in val_ev if x["model"]==r["model"])
            assert int(v["instances"])==10
            assert int(v["verified"])==10
            val_time=float(v['estimated_300_s']);load=float(v['model_init_s'])
        r.update(est_train_gpu_h_per10k=10000/r['instances_s']/3600,est_val300_s=val_time,load_s=load)
        rows.append(r)
    rows.sort(key=key);val.sort(key=key)
    jobs=defaultdict(float)
    baseline_costs={}
    for p in (OUT/"ev/public-distance").glob("*-baseline-b*-cuda.json"):
        d=read(p)
        assert d["status"]=="complete"
        for stage in {v["stage"] for v in d["trainer_rows"]}:
            u=[v for v in d["trainer_rows"] if v["stage"]==stage and not v["warmup"]]
            baseline_costs[stage]=mean(v["seconds"] for v in u)
    assert set(baseline_costs)=={"lin","soft","hard"}
    for r in rows:
        m,v,s=r['model'],r['view'],r['mode']
        name=NAMES[m]+"/"+v.upper()
        # An update during EMA uses the EMA stage's measured effective B.
        if s=='lin-ema':
            examples=min(100000,1000*r['effective_batch'])
            validations=0
        elif s=='lin':
            ema=next(x for x in rows if x['mode']=='lin-ema')
            examples=100000-min(100000,1000*ema['effective_batch'])
            validations=10
        elif m=='chen':
            examples=50000;validations=5
        else:
            examples=100000;validations=10
        jobs[name]+=examples/r['instances_s']/3600+validations*r['est_val300_s']/3600
        if s not in ('lin','hard'):jobs[name]+=r['load_s']/3600
        checks=0
        if s=='lin':
            checks=math.floor((examples/r["effective_batch"])/100)
        elif m=='chen':
            # Preserve 250 updates per trainer epoch. Include the final partial epoch in each stage.
            checks=math.ceil(examples/(250*r["effective_batch"]))
        r["scenario_paired_baseline_checks"]=checks
        r["paired_baseline_s"]=baseline_costs.get(s,0)
        jobs[name]+=checks*r["paired_baseline_s"]/3600
        r.update(scenario_examples=examples,scenario_validations=validations)
    schedules=[schedule(list(jobs.items()), n) for n in [1,3,4]]
    csv_table(OUT/"budget.csv",rows)
    (OUT/"schedule.json").write_text(json.dumps(dict(task_hours=jobs,schedules=schedules),indent=2,ensure_ascii=False)+"\n")
    exemplars=[]
    for r in val:
        exemplars.append((NAMES[r['model']],r['view'].upper(),f"{r['valid']}/{r['attempts']}",
           f"{r['feasible_candidates']}/{r['total_candidates']}",f"{r['sum_km']:.2f}",f"{r['mean_km']:.2f}",r["decode"],
           f"{r['load_s']:.2f}",f"{r['sync_model_s']:.2f}",f"{r['total_s']:.2f}",
           f"{r['allocated_mib']:.0f}/{r['reserved_mib']:.0f}"))
    train_table=[]
    for r in rows:
        train_table.append((NAMES[r['model']],r['view'].upper(),(MODES[r['mode']]+("·稳定式" if "stable-effective" in r["receipt"] else "")),
           (f"采集{r['microbatch']}，每步{r['effective_batch']}×1" if r["model"]=="terran" else f"{r['microbatch']} × {r['accumulation']} = {r['effective_batch']}"),r["optimizer_steps_per_update"],f"{r['seconds_per_cycle']:.3f}",f"{r['instances_s']:.2f}",
           f"{r['peak_allocated_mib']:.0f}/{r['peak_reserved_mib']:.0f}",f"{r['est_train_gpu_h_per10k']:.4f}",f"{r['est_val300_s']:.1f}"))
    wall=[]
    for r in schedules:
        parts=["、".join(b)+f"（{sum(jobs[t] for t in b):.2f} h）" for b in r["cards_jobs"]]
        wall.append((r['cards'],f"{r['hours']:.2f}","<br>".join(f"卡{i+1}　{x}" for i,x in enumerate(parts))))
    tables=["## 十城作者权重推理实测",markdown(["模型","视图","可行/实例","可行/全部候选","合计 km","均值 km","每例解码","加载 s","同步模型 s","端到端 s","显存 MiB 分配/保留"],exemplars),
            "## 单卡训练实测及每遍预算",markdown(["模型","视图","方式","微批 × 累积 = 每步有效批","优化步/周期","整周期 s 实测","实例/s 实测","显存 MiB 分配/保留","每万例卡时 估","验证 300 例 s 估"],train_table),
            "## 独立任务排期（外推）",markdown(["2080 Ti 卡数","总墙时 h","各卡串行任务及占用时长"],wall)]
    (OUT/"tables.md").write_text("\n\n".join(tables))
    print(json.dumps(schedules,ensure_ascii=False));print(max(jobs.items(),key=lambda p:p[1]))

if __name__=="__main__":
    main()

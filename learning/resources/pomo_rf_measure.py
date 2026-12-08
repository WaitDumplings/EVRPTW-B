"""Warm, synchronized, end-to-end public Cus100 training and inference receipts."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adapters.paths import DEPS
from replay import evaluate
from runtime import file_hash, load_view, write_json


def check_batch(tasks, entries, sequences, rewards, scales, *, best_feasible=False):
    """Independently check every candidate's raw-unit reward and feasibility.
    Replay the model's winner for each instance with the shared CPU evaluator.
    """
    records = []
    for task, entry, seq, reward, scale in zip(tasks, entries, sequences, rewards, scales, strict=True):
        nodes = task.nodes
        n = task.info["customer_count"]
        candidates = len(seq)
        if n<1 or len(nodes) != n+1 or seq.min()<0 or seq.max()>n:
            raise ValueError("wrong source node indexing")
        if not np.all(np.isfinite(reward)):
            raise ValueError("nonfinite road reward")
        path = np.pad(seq, ((0,0),(1,1)), constant_values=0)
        road = task.matrices["shortest_distance_m"]
        raw_cost = road[path[:,:-1],path[:,1:]].sum(-1)
        if not np.allclose(raw_cost, -reward*scale, rtol=2e-6, atol=.015):
            raise ValueError("per-candidate road reward disagrees with original instance matrix")
        visits = np.zeros((candidates,n+1),dtype=np.int32)
        np.add.at(visits, (np.arange(candidates)[:,None], seq), 1)
        legal = (visits[:,1:]==1).all(-1)
        vehicle = json.loads(task.info["vehicle_json"])
        demand = nodes["demand_cm3"].to_numpy()
        used = np.zeros(candidates)
        timed = task.info["problem_type"]=="vrptw"
        if timed:
            clock = np.full(candidates, vehicle["operating_window_s"][0],dtype=np.float64)
            duration = task.matrices["shortest_distance_time_s"]
            ready, due, service = [nodes[k].to_numpy() for k in ("ready_s","due_s","service_s")]
        for j in range(1,path.shape[1]):
            node = path[:,j]
            depot = node==0
            used += demand[node]
            legal &= used <= vehicle["cargo_capacity_cm3"]+1e-6
            used[depot]=0
            if timed:
                arrival = clock+duration[path[:,j-1],node]
                begin = np.maximum(arrival,ready[node])
                legal &= np.where(depot,arrival<=vehicle["operating_window_s"][1]+1e-8,begin<=due[node]+1e-8)
                clock = np.where(depot, vehicle["operating_window_s"][0], begin+service[node])
        best = int(np.where(legal, raw_cost, np.inf).argmin()) if best_feasible else int(reward.argmax())
        routes, route = [], [0]
        for node in path[best,1:]:
            if node:
                route.append(int(node))
            elif len(route)>1:
                routes.append(route+[0])
                route=[0]
        sample = dict(instance_id=entry["instance_id"], sha256=entry["sha256"], city=entry["city"],
                      n=n, matrix_sha256=hashlib.sha256(road.tobytes()).hexdigest(),
                      candidates=candidates, feasible_candidates=int(legal.sum()),
                      objective_scale_m=float(scale), selected_reward=float(reward[best]),
                      max_reward_error_m=float(np.max(np.abs(raw_cost+reward*scale))),
                      route=routes, feasible=bool(legal[best]))
        if timed:
            sample["travel_time_matrix_sha256"]=hashlib.sha256(duration.tobytes()).hexdigest()
        if legal[best]:
            verified=evaluate(task,routes)
            if not verified["valid"] or verified["customers"]!=n or not math.isclose(verified["distance_m"], raw_cost[best],rel_tol=1e-12):
                raise ValueError("winner disagrees with shared replay")
            sample["replay"]=verified
        records.append(sample)
    return records


def run_batch(model, entries, view, train, accumulation=1, micro_index=0):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    tasks=[]
    for row in entries:
        path=Path(row["path"])
        if file_hash(path)!=row["sha256"]:
            raise ValueError(f"instance changed: {path}")
        task=load_view(path,view)
        if task.info["instance_id"]!=row["instance_id"]:
            raise ValueError("decoder returned another instance")
        tasks.append(task)
    torch.cuda.synchronize()
    inputs_s=time.perf_counter()-start
    if accumulation == 1:
        seq,reward,scales,stats=model.batch(tasks,train)
    else:
        seq,reward,scales,stats=model.batch(tasks,train,accumulation,micro_index)
    torch.cuda.synchronize()
    model_s=time.perf_counter()-start-inputs_s
    cases=check_batch(tasks,entries,seq,reward,scales)
    torch.cuda.synchronize()
    if train:
        stepped = micro_index + 1 == accumulation
        if stats.get("optimizer_step", True) != stepped:
            raise RuntimeError("optimizer stepped at an unexpected accumulation boundary")
        if (stepped and (stats["grad_norm"]<=0 or stats["parameter_delta"]<=0)) or not np.isfinite(list(stats.values())).all():
            raise RuntimeError(f"incomplete optimizer step: {stats}")
        if any(r["feasible_candidates"]!=r["candidates"] for r in cases):
            raise ValueError("training rollout contained an infeasible candidate")
    return dict(e2e_s=time.perf_counter()-start, read_and_hash_s=inputs_s, model_sync_s=model_s,
                cases=cases, update=stats,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def run_update(model, entries, view, microbatch, accumulation):
    if accumulation == 1:
        return run_batch(model, entries, view, True)
    if len(entries) != microbatch * accumulation:
        raise ValueError("incomplete accumulated update")
    torch.cuda.synchronize()
    start = time.perf_counter()
    batches = []
    for index in range(accumulation):
        group = entries[index * microbatch:(index + 1) * microbatch]
        batches.append(run_batch(model, group, view, True, accumulation, index))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(e2e_s=seconds, read_and_hash_s=sum(b["read_and_hash_s"] for b in batches),
                model_sync_s=sum(b["model_sync_s"] for b in batches),
                cases=[case for b in batches for case in b["cases"]],
                update=batches[-1]["update"], microbatch_updates=[b["update"] for b in batches],
                peak_allocated_mib=max(b["peak_allocated_mib"] for b in batches),
                peak_reserved_mib=max(b["peak_reserved_mib"] for b in batches))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["pomo","rf"],required=True)
    parser.add_argument("--view",choices=["cvrp","vrptw"],required=True)
    parser.add_argument("--manifest",type=Path,default=Path("outputs/cus100-2080ti/manifest.json"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--batch",nargs="+",type=int,default=[1,2,4,8,16])
    parser.add_argument("--accumulation",type=int,default=1)
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--val-batch",type=int,default=1)
    parser.add_argument("--phases",choices=["all","val","train"],default="all")
    args=parser.parse_args()
    if args.model=="pomo" and args.view!="cvrp":
        parser.error("POMO only supports CVRP")
    if args.accumulation != 1 and args.model != "rf":
        parser.error("gradient accumulation is only implemented for RF")
    if any(v<1 for v in [*args.batch,args.val_batch,args.repeats,args.accumulation]):
        parser.error("batch and repetition counts must be positive")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "2080 Ti" not in torch.cuda.get_device_name(0):
        raise RuntimeError("use gpu.sh on the designated single RTX 2080 Ti")
    torch.set_num_threads(1)
    from learning.resources.pomo_batch import PomoRunner
    from learning.resources.rf_batch import RfRunner
    cls={"pomo":PomoRunner,"rf":RfRunner}[args.model]
    manifest=json.loads(args.manifest.read_text())
    deps=DEPS/"learning"
    args.out.parent.mkdir(parents=True,exist_ok=True)
    receipt=dict(model=args.model,view=args.view,command=shlex.join([sys.executable,*sys.argv]),
                 visible_gpu=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(0),
                 torch=torch.__version__,cuda=torch.version.cuda,seed=42,val=[],train=[],
                 manifest_sha256=file_hash(args.manifest),
                 packages={p:importlib.metadata.version(p) for p in ("torch","numpy","pyarrow")},
                 timing="end-to-end SHA+Parquet read, feature conversion, transfers, complete native decode, optimizer for training, all-candidate CPU road reward/feasibility audit, selected route shared replay; synchronized CUDA boundaries; input files may be OS-cached")
    if args.model=="rf":
        receipt["packages"].update({p:importlib.metadata.version(p) for p in ("tensordict","torchrl","rl4co","lightning")})
    def new_model():
        torch.manual_seed(42)
        torch.cuda.synchronize()
        start=time.perf_counter()
        model=cls(deps,args.view,"cuda")
        torch.cuda.synchronize()
        return model,time.perf_counter()-start
    model,load_s=new_model()
    receipt.update(load_s=load_s,config=model.config,checkpoint_sha256=file_hash(model.checkpoint))
    if args.phases!="train":
        receipt["val_warm"]=run_batch(model,manifest["train"][:args.val_batch],args.view,False)
        for i in range(0,len(manifest["val"]),args.val_batch):
            batch=run_batch(model,manifest["val"][i:i+args.val_batch],args.view,False)
            receipt["val"].append(batch)
            write_json(args.out,receipt)
    del model
    if args.phases!="val":
        for b in args.batch:
            torch.cuda.empty_cache()
            model,_=new_model()
            passes=[]
            effective = b * args.accumulation
            point=dict(microbatch=b,accumulation=args.accumulation,effective_batch=effective,updates=passes)
            receipt["train"].append(point)
            try:
                train=manifest["train"]
                if (args.repeats+1)*effective>len(train):
                    raise ValueError("manifest too small for distinct warm/timed examples")
                point["warm"]=run_update(model,train[:effective],args.view,b,args.accumulation)
                for j in range(args.repeats):
                    passes.append(run_update(model,train[(j+1)*effective:(j+2)*effective],
                                             args.view,b,args.accumulation))
                point["instances_per_second"]=len(passes)*effective/sum(p["e2e_s"] for p in passes)
                point["status"]="ok"
            except (RuntimeError,ValueError) as err:
                point["status"]="failed"
                point["error"]=str(err)
            write_json(args.out,receipt)
            del model
            if point["status"]!="ok":
                break
    write_json(args.out,receipt)
    print(args.out, [(p["microbatch"],p["status"],p.get("instances_per_second")) for p in receipt["train"]], flush=True)


if __name__=="__main__":
    main()

"""Reopen published inputs and independently replay routes captured from actual CUDA batches."""
import hashlib
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/cus100-2080ti"
sys.path.insert(0, str(ROOT))
os.environ.setdefault("EVRPTWD_READER", str(ROOT / ".deps/learning/EVRPTW-D-HF"))
from replay import InvalidRoute, evaluate
from runtime import file_hash, load_view, write_json

def read(p):
    return json.loads(p.read_text())

def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

def main():
    manifest = read(OUT / "manifest.json")
    entries = {r["instance_id"]: r for r in manifest["train"] + manifest["val"]}
    expected = [r["instance_id"] for r in manifest["val"]]
    rows = []

    @lru_cache(maxsize=100)
    def source(instance, view):
        entry = entries[instance]
        path = Path(entry["path"])
        assert file_hash(path) == entry["sha256"]
        task = load_view(path, view)
        assert task.info["instance_id"] == instance
        return task

    def check(instance, view, routes, checksum, raw_m, valid, model, group, receipt, reward_error):
        task = source(instance, view)
        nodes = task.nodes.to_pylist()
        matrix = task.matrices["shortest_distance_m"]
        customer_ids = {r["node_idx"] for r in nodes if r["type"] == "customer"}
        assert len(customer_ids) == 100 and matrix.shape == (len(nodes), len(nodes))
        assert digest(matrix) == checksum
        assert math.isfinite(reward_error) and reward_error < 1.0
        road_m = math.fsum(float(matrix[i, j]) for route in routes for i, j in zip(route,route[1:]))
        assert math.isclose(raw_m, road_m, rel_tol=1e-12, abs_tol=1e-5)
        try:
            actual = evaluate(task, routes)
        except InvalidRoute as ex:
            actual = dict(valid=False, reason=str(ex))
        assert actual["valid"] == valid
        assert not valid or actual["customers"] == 100
        served = [i for route in routes for i in route if i in customer_ids]
        rows.append(dict(group=group, model=model, view=view, instance_id=instance,
                         city=entries[instance]["city"], file_sha256=entries[instance]["sha256"],
                         distance_matrix_sha256=checksum, matrix_shape=list(matrix.shape),
                         travel_time_sha256=digest(task.matrices["shortest_distance_time_s"]) if view!="cvrp" else None,
                         asymmetric_pairs=int(np.count_nonzero(np.triu(matrix != matrix.T,1))),
                         served=len(set(served)), customer_visits=len(served), candidate_reward_error_m=reward_error,
                         distance_m=road_m, replay=actual, receipt=str(receipt.relative_to(OUT))))

    for folder, basenames in (("pr",("pomo-cvrp","rf-cvrp","rf-vrptw")),
                        ("road",("rrnco-cvrp","rrnco-radar-cvrp","matnet-radar-cvrp","rrnco-vrptw","rrnco-radar-vrptw"))):
        for name in basenames:
            base = OUT/folder/(name+".json")
            doc = read(base)
            model, view = doc["model"], doc["view"]
            if folder == "pr":
                b2 = next(x for x in doc["train"] if x["microbatch"] == 2)["warm"]["cases"]
                cases = [x for b in doc["val"] for x in b["cases"]]
            else:
                train_path = OUT / folder / (name+"-native-ladder.json") if model=="matnet-radar" else base
                b2 = next(x for x in read(train_path)["training"] if x["microbatch"]==2)["warmup"]["instances_detail"]
                suffix = "-official-b1.json" if model != "matnet-radar" and (model,view)!=("rrnco","vrptw") else "-val-b1.json"
                val_path = OUT / folder / (name + suffix)
                val_doc = read(val_path)
                cases = [x for b in val_doc["validation"] for x in b["instances_detail"]]
            assert len(b2)==2 and len({x["instance_id"] for x in b2})==2
            assert [x["instance_id"] for x in cases] == expected
            for group, seq in (("gpu_train_B2",b2),("val_ten_cities",cases)):
                for x in seq:
                    if folder == "pr":
                        route, rep, key = x["route"], x["replay"], "matrix_sha256"
                    else:
                        if x["selected"] is None:
                            raise ValueError(f"{name} has no valid candidate")
                        rep, key = x["selected"], "source_matrix_sha256"
                        route = rep["routes"]
                    check(x["instance_id"], view, route, x[key], rep["distance_m"], rep["valid"],
                          model, group, (val_path if group == "val_ten_cities" else train_path) if folder == "road" else base, x["max_reward_error_m"])
    for model, prefix in (("lin","lin"),("lin","lin-ema"),("chen","chen"),("terran","terran-mb4")):
        base = OUT/"ev/public-distance"/(prefix+"-train-b2-cuda.json")
        doc = read(base)
        seen = set()
        for batch in doc["trainer_rows"]:
            stage = batch["stage"]
            if stage in seen:
                continue
            cases = batch["cases"]
            assert len({r["instance_id"] for r in cases})==2
            for x in cases:
                check(x["instance_id"],"evrptw",x["routes"],x["road_matrix_sha256"],x["road_route_m"],
                      x["replay"]["valid"],model+"/"+stage,"gpu_train_B2",base,
                      abs(x["road_route_m"]-1000*x["native_distance_km"]))
            seen.add(stage)
    assert len(rows)==106, (len(rows), 'expected 80 validation winners + 2 per each of 13 training stages')
    write_json(OUT/"audit.json",dict(rows=rows, checked=len(rows)))
    print(len(rows), "saved GPU routes independently verified against source inputs")

if __name__ == "__main__":
    main()

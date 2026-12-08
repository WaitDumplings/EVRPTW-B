#!/usr/bin/env python3
"""Verify a host's Cus100 records, or all four hosts, and replay every reported winner."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "releases/cus100-test-v1"
SPLITS = ("test1", "test2")
sys.path.insert(0, str(ROOT))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def expected_combinations(config, scope):
    jobs = config["jobs"]
    check(len(jobs) == len({(job["method"], job["view"]) for job in jobs.values()}) == 11,
          "release must declare 11 distinct method/view pairs")
    assigned = {}
    for host, slots in config["hosts"].items():
        for slot in slots:
            for entry in slot:
                for split in entry["splits"]:
                    key = entry["job"], split
                    check(key not in assigned, f"duplicate release assignment {key}")
                    assigned[key] = host
    check(set(assigned) == {(j, s) for j in jobs for s in SPLITS},
          "release must assign all 22 method/view/split combinations")
    check(scope == "all" or scope in config["hosts"], f"unrecognized scope {scope}")
    return sorted(key for key, host in assigned.items() if scope == "all" or host == scope)


def get_rows(source):
    if source.is_dir():
        tree = source / "records"
        if not tree.is_dir() and source.name == "records":
            tree = source
        if tree.is_dir():
            files = sorted(tree.rglob("*.json"))
            check(files, f"no individual records in {tree}")
            for path in files:
                row = json.loads(path.read_text())
                expected = tree / row["job"] / row["split"] / (row["instance_id"] + ".json")
                check(path == expected, f"record filename and contents disagree: {path}")
                yield row
            return
        source = source / "records.jsonl"
    check(source.is_file() and source.suffix == ".jsonl", f"missing record tree or JSONL: {source}")
    with source.open() as f:
        for number, line in enumerate(f, 1):
            check(line.strip(), f"blank record at {source}:{number}")
            yield json.loads(line)


def read_manifests(data_root):
    catalog_hash = digest(data_root / "index.parquet")
    splits = {}
    seen = set()
    for split in SPLITS:
        path = RELEASE / f"instances-{split}.json"
        doc = json.loads(path.read_text())
        rows = doc["rows"]
        check(doc["index_sha256"] == catalog_hash and doc["split"] == split and len(rows) == 500,
              f"catalog or frozen manifest mismatch in {split}")
        for i, row in enumerate(rows):
            check(row["split"] == split and row["n"] == 100 and row["ordinal"] == i and
                  row["seed"] == 5678 + i and row["instance_id"] not in seen, f"invalid frozen row {split}/{i}")
            seen.add(row["instance_id"])
        splits[split] = rows, digest(path)
    return splits


def finite_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def verify_metadata(row, manifest, manifest_sha, job, weight, common):
    ident = (row["job"], row["split"], row["instance_id"])
    expected = dict(common, method=job["method"], view=job["view"], adapter_revision=job["revision"], manifest_sha256=manifest_sha,
                    weight_sha256=weight["sha256"], candidate_batch=job["candidate_batch"],
                    attempts=job["attempts"], expected_attempts=job["attempts"], instance_batch=1)
    expected.update({k: manifest[k] for k in ("n", "split", "city", "ordinal", "seed", "instance_id", "sha256",
                                               "solver_input_sha256")})
    if job["family"] == "ev":
        expected["inference_batch"] = job["candidate_batch"]
        if isinstance(job["max_steps"], int):
            expected["max_steps"] = job["max_steps"]
        else:
            check(type(row["max_steps"]) is int and row["max_steps"] > 0, f"{ident}: invalid environment horizon")
    for k, v in expected.items():
        check(type(row.get(k)) is type(v) and row[k] == v, f"{ident}: expected {k}={v!r}, received {row.get(k)!r}")
    check(all(isinstance(row[k], str) and row[k].strip() for k in ("gpu_name", "gpu_uuid")),
          f"{ident}: missing GPU identity")
    check(finite_time(row["inference_s"]) and finite_time(row["replay_s"]), f"{ident}: invalid timing")
    count = row["feasible_candidates"]
    check(type(row["feasible"]) is bool and type(count) is int and 0 <= count <= row["attempts"]
          and bool(count) == row["feasible"], f"{ident}: inconsistent candidate counts")
    if row["feasible"]:
        check(row["routes"] and finite_time(row["distance_m"]) and type(row["vehicles"]) is int and row["vehicles"] >= 1,
              f"{ident}: feasible record missing winner metrics")
        if row["view"] == "evrptw":
            check(type(row["charging_stops"]) is int and row["charging_stops"] >= 0,
                  f"{ident}: invalid EV charging stops")
    else:
        check(row["routes"] in (None, []) and row["distance_m"] is None and row["vehicles"] in (None, 0)
              and row["charging_stops"] in (None, 0), f"{ident}: failed candidates cannot supply a winning route")


def verify_winner(row, task, evaluate):
    result = evaluate(task, row["routes"])
    ident = (row["job"], row["split"], row["instance_id"])
    check(result["valid"] and result["customers"] == row["n"], f"{ident}: invalid winner")
    check(math.isclose(result["distance_m"], row["distance_m"], rel_tol=1e-12, abs_tol=1e-6)
          and result["vehicles"] == row["vehicles"], f"{ident}: winning distance or vehicles differ")
    if row["view"] == "evrptw":
        check(result["charging_visits"] == row["charging_stops"], f"{ident}: winning EV charging stops differ")
    else:
        check(row["charging_stops"] in (None, 0), f"{ident}: unexpected charging stops in {row['view']}")


def verify_and_summarize(args, config, common):
    from replay import evaluate
    from runtime import load_view

    combinations = expected_combinations(config, args.scope)
    host_for = {(t["job"], s):host for host, slots in config["hosts"].items()
                for slot in slots for t in slot for s in t["splits"]}
    splits = read_manifests(args.data_root)
    weights = json.loads((RELEASE / "weights.json").read_text())
    expected = {(job, split, m["instance_id"]) for job, split in combinations for m in splits[split][0]}
    data = {}
    for source in args.inputs:
        for row in get_rows(source):
            key = row["job"], row["split"], row["instance_id"]
            check(key in expected, f"{source}: foreign record {key}")
            check(key not in data, f"{source}: duplicate record {key}")
            data[key] = row
    missing = expected - data.keys()
    check(not missing, f"missing {len(missing)} records, first {sorted(missing)[:5]}")

    # Reuse raw matrices across methods at each instance. This keeps all 11,000
    # winners auditable without maintaining thousands of input matrices in RAM.
    for split, (entries, manifest_sha) in splits.items():
        jobs = [j for j, s in combinations if s == split]
        if not jobs:
            continue
        for m in entries:
            path = args.data_root / m["relative_path"]
            check(digest(path) == m["sha256"], f"input hash changed: {path}")
            tasks = {}
            for job in jobs:
                row = data[job, split, m["instance_id"]]
                verify_metadata(row, m, manifest_sha, config["jobs"][job], weights[job],
                                dict(common, host_role=host_for[job, split]))
                if row["feasible"]:
                    view = row["view"]
                    if view not in tasks:
                        tasks[view] = load_view(path, view)
                        info = tasks[view].info
                        check(info["instance_id"] == row["instance_id"] and info["problem_type"] == view
                              and info["customer_count"] == 100, f"view or raw node count mismatch: {path}")
                    verify_winner(row, tasks[view], evaluate)

    records, summary = [], []
    for j, split in combinations:
        batch = [data[j, split, m["instance_id"]] for m in splits[split][0]]
        feasible = [r for r in batch if r["feasible"]]
        records.extend(batch)
        summary.append(dict(job=j, method=config["jobs"][j]["method"], view=config["jobs"][j]["view"],
                            split=split, instances=len(batch), feasible=len(feasible), infeasible=len(batch)-len(feasible),
                            feasible_mean_distance_km=statistics.fmean(r["distance_m"]/1000 for r in feasible) if feasible else None,
                            feasible_mean_vehicles=statistics.fmean(r["vehicles"] for r in feasible) if feasible else None,
                            mean_inference_s=statistics.fmean(r["inference_s"] for r in batch),
                            mean_replay_s=statistics.fmean(r["replay_s"] for r in batch),
                            gpu_uuids=",".join(sorted({r["gpu_uuid"] for r in batch})),
                            candidate_batch=config["jobs"][j]["candidate_batch"], instance_batch=1))
    return records, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--deps", type=Path, required=True, help="root containing learning/EVRPTW-D-HF")
    args = parser.parse_args()
    reader = args.deps.resolve() / "learning/EVRPTW-D-HF"
    check((reader/"instance_file.py").is_file(), f"reader checkout missing: {reader}")
    os.environ["EVRPTWD_READER"] = str(reader)
    from learning.cus100_test.protocol import release_head
    head = release_head()
    common = dict(release_sha=head, config_sha256=digest(RELEASE/"config.json"),
                  weights_index_sha256=digest(RELEASE/"weights.json"))
    config = json.loads((RELEASE/"config.json").read_text())
    records, summary = verify_and_summarize(args, config, common)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        staging = Path(temp)
        with (staging/"records.jsonl").open("w") as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",",":"), allow_nan=False)+"\n")
        with (staging/"summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        audit = dict(common, scope=args.scope, records=len(records), combinations=len(summary),
                     winners_replayed=sum(r["feasible"] for r in records), unique_method_view_split_instance_keys=len(records),
                     data_index_sha256=digest(args.data_root/"index.parquet"),
                     records_sha256=digest(staging/"records.jsonl"), summary_sha256=digest(staging/"summary.csv"))
        (staging/"audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
        for name in ("records.jsonl","summary.csv","audit.json"):
            (staging/name).replace(args.out/name)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

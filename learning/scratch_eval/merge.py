"""Verify all scratch selections, identities and winning paths before emitting result tables."""
import csv
import json
import os
from pathlib import Path
import statistics
import tempfile

from .protocol import HOSTS, OWNER, SPECS, atomic, check, identity, read, sha, test_manifests
from .selection import validate_gate
from .testing import row_identity, verify_row


def merge(args):
    os.environ["EVRPTWD_READER"] = str(args.deps.resolve() / "learning/EVRPTW-D-HF")
    from scripts.merge_cus100_test import get_rows, verify_winner
    from replay import evaluate
    from runtime import load_view

    common = identity()
    gate = validate_gate(read(args.gate), common)
    jobs = sorted(OWNER if args.scope == "all" else HOSTS[args.scope])
    splits = test_manifests(args.data_root)
    records = {}
    for source in args.inputs:
        for row in get_rows(source):
            key = row["method"], row["view"], row["split"], row["instance_id"]
            check(key not in records, f"duplicate method/view/split/instance key {key}")
            records[key] = row
    check(len(records) == len(jobs) * 1000, "wrong number of host or global records")
    for split, (manifest, msha) in splits.items():
        for row in manifest:
            path = args.data_root / row["relative_path"]
            check(sha(path) == row["sha256"], f"input file changed: {path}")
            tasks = {}
            for job in jobs:
                spec = SPECS[job]
                view = spec["view"]
                key = spec["method"], view, split, row["instance_id"]
                check(key in records, f"missing {key}")
                record = records[key]
                verify_row(record, row_identity(job, gate, row, msha))
                if record["feasible"]:
                    if view not in tasks:
                        tasks[view] = load_view(path, view)
                        info = tasks[view].info
                        check(info["instance_id"] == row["instance_id"] and info["customer_count"] == 100
                              and info["problem_type"] == view, f"wrong problem loaded for {key}")
                    verify_winner(record, tasks[view], evaluate)

    output, summary = [], []
    for job in jobs:
        spec = SPECS[job]
        for split, (manifest, _) in splits.items():
            rows = [records[spec["method"], spec["view"], split, r["instance_id"]] for r in manifest]
            output.extend(rows)
            good = [r for r in rows if r["feasible"]]
            summary.append(dict(job=job, method=spec["method"], view=spec["view"], split=split, instances=len(rows),
                                feasible=len(good), infeasible=len(rows)-len(good),
                                feasible_mean_distance_km=statistics.fmean(r["distance_m"]/1000 for r in good) if good else None,
                                feasible_mean_vehicles=statistics.fmean(r["vehicles"] for r in good) if good else None,
                                mean_inference_s=statistics.fmean(r["inference_s"] for r in rows),
                                gpu_name=", ".join(sorted({r["gpu_name"] for r in rows})),
                                instance_batch=rows[0]["instance_batch"], candidate_batch=rows[0]["candidate_batch"],
                                mean_replay_s=statistics.fmean(r["replay_s"] for r in rows), host_role=OWNER[job],
                                gpu_uuids=", ".join(sorted({r["gpu_uuid"] for r in rows})),
                                run_id=rows[0]["run_id"], best_epoch=rows[0]["best_epoch"],
                                best_sha256=rows[0]["best_sha256"]))
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp)
        with (stage/"records.jsonl").open("w", encoding="utf-8") as f:
            for r in output:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",",":")) + "\n")
        with (stage/"summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        audit = dict(**common, weights_index_sha256=gate["checkpoints_sha256"], scope=args.scope,
                     unique_method_view_split_instance_keys=len(records), records=len(records), combinations=len(summary),
                     winners_replayed=sum(s["feasible"] for s in summary), records_sha256=sha(stage/"records.jsonl"),
                     summary_sha256=sha(stage/"summary.csv"))
        atomic(stage/"audit.json", audit)
        for name in ("records.jsonl","summary.csv","audit.json"):
            (stage/name).replace(args.out/name)
    print(json.dumps(audit, indent=2))

"""Aggregate completed EV GPU receipts and retain failed or truncated ladders."""
import csv
import json
from pathlib import Path


OUT = Path(__file__).resolve().parents[2] / "outputs/cus100-2080ti/ev"


def write(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    train = []
    validation = []
    for path in sorted((OUT / "public-distance").glob("*-cuda.json")):
        run = json.loads(path.read_text())
        if run["status"] != "complete":
            continue
        rows = [r for r in run["trainer_rows"] if not r["warmup"]]
        args, cfg = run["args"], run["config"]
        if args["mode"] == "baseline":
            continue
        if args["mode"] != "train":
            candidates = sum(r["candidates"] for r in rows)
            n_cases = sum(len(r["cases"]) for r in rows)
            valid = sum(c["replay"]["valid"] and c.get("native_verified", True) and
                        c.get("native_success", c.get("native_success_count", 1) > 0)
                        for r in rows for c in r["cases"])
            estimated = cfg.get("estimated_300_seconds", cfg.get("estimated_300_seconds_100_candidates"))
            validation.append(dict(model=args["model"], evaluation=args["mode"], instances=len(rows),
                                   candidates=candidates, verified=valid, replayed=n_cases,
                                   public_replay_feasible=sum(c["replay"]["valid"] for r in rows for c in r["cases"]),
                                   measured_seconds=sum(r["read_s"] + r["candidates_with_replay_s"] for r in rows),
                                   peak_mib=max(r["peak_allocated_bytes"] for r in rows)/2**20,
                                   model_init_s=cfg["random_initialization_seconds"],
                                   estimated_300_s=estimated, receipt=path.name))
            continue
        for stage in sorted({r["stage"] for r in rows}):
            steps = [r for r in rows if r["stage"] == stage]
            cases = [c for r in steps for c in r["cases"]]
            baseline = [c for r in steps for c in r.get("baseline", [])]
            elapsed = sum(r["seconds"] for r in steps)
            count = len(cases)
            success = sum(c["native_success_count"] for c in cases)
            candidates = sum(c["candidates"] for c in cases)
            budget = sum(c["horizon_exhausted"] for c in cases)
            short = sum(c.get("native_truncated", 0) for c in cases)
            bshort = sum(c["truncated"] for c in baseline)
            audit_known = all("native_truncated" in c for c in cases) and (
                stage not in {"lin", "hard", "soft"} or len(baseline) == count)
            replay_ok = all(c["distance_agrees"] and (stage=="soft" or c["replay"]["valid"]) and
                            c.get("all_success_candidates_raw_verified",c["native_success_count"])==c["native_success_count"]
                            for c in cases)
            updates_ok = all(s["grad_norm_after_clipping"]>0 and s["first_parameter_max_delta"]>0
                             for r in steps for s in r["optimizer_steps"])
            eligible = audit_known and not (short or bshort or budget) and candidates == success and replay_ok and updates_ok
            subdivisions = min(args["batch"],args.get("ppo_minibatches",1)) if args["model"]=="terran" else 1
            train.append(dict(model=args["model"], stage=stage, microbatch=args["batch"], accum=1,
                              effective_batch=args["batch"]//subdivisions, ppo_minibatches=subdivisions,
                              ppo_step_chunk=args.get("ppo_step_chunk",4) if args["model"]=="terran" else None,
                              raw_instances=count, timed_cycles=len(steps),
                              opt_steps_per_cycle=len(steps[0]["optimizer_steps"]),
                              mean_update_s=elapsed/len(steps), min_update_s=min(r["seconds"] for r in steps),
                              max_update_s=max(r["seconds"] for r in steps), instances_per_second=count/elapsed,
                              peak_allocated_mib=max(r["peak_allocated_bytes"] for r in steps)/2**20,
                              peak_reserved_mib=max(r["peak_reserved_bytes"] for r in steps)/2**20,
                              actors_success=success, actors_candidates=candidates, actor_budget_exhausted=budget,
                              actor_truncated=short if audit_known else None,
                              baseline_truncated=bshort if audit_known else None,
                              baseline_verified_termination=audit_known,
                              raw_feasible_selection=sum(c["replay"]["valid"] for c in cases),
                              raw_dist_agrees=sum(c["distance_agrees"] for c in cases),
                              clean_projection_allowed=eligible,
                              estimated_hours_per_10000=10000*elapsed/count/3600 if eligible else None,
                              receipt=path.name))
    write("train.csv", sorted(train, key=lambda r:(r["model"],r["stage"],r["microbatch"])))
    write("validation.csv", validation)


if __name__ == "__main__":
    main()

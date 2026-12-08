"""Check local training evidence and freeze one global, host-portable test index."""
import csv
import math

from .protocol import (CHEN_SOFT_END, CONF, EPOCHS, OWNER, TAG, TRAIN_VAL, atomic, budget,
                       check, checkpoint_meta, expect, hex64, identity, objsha, read, sha, train_val_manifest)


def inspect_receipt(receipt, job, common):
    expect(receipt, {**common, "job": job, "host": OWNER[job], "epochs": 1000, "exposures": 10_000_000},
           "checkpoint receipt")
    check(isinstance(receipt["run_id"], str) and receipt["run_id"], "missing run ID")
    for k in ("best_sha256", "last_sha256", "run_config_sha256", "train_curve_sha256",
              "val_curve_sha256", "complete_sha256"):
        check(hex64(receipt[k]), "invalid " + k)
    epoch = receipt["best_epoch"]
    check(epoch in EPOCHS and (job != "chen-evrptw" or epoch > CHEN_SOFT_END), "ineligible best epoch")
    history = receipt["validations"]
    check([r["epoch"] for r in history] == EPOCHS, "incomplete selection evidence")
    for r in history:
        check(hex64(r["sha256"]) and hex64(r["checkpoint_sha256"]), "invalid validation digest")
        check(type(r["feasible"]) is int and 0 <= r["feasible"] <= 300, "invalid validation counts")
    selected = next(r for r in history if r["epoch"] == epoch)
    eligible = [r for r in history if job != "chen-evrptw" or r["epoch"] > CHEN_SOFT_END]
    check(selected["feasible"] == max(r["feasible"] for r in eligible), "best does not maximize feasibility")
    check(selected["checkpoint_sha256"] == receipt["best_sha256"], "best differs from validated checkpoint")


def index_job(job_dir, out):
    from learning.campaign.worker import choose_best
    import torch

    common = identity()
    job = job_dir.name
    complete = read(job_dir / "complete.json")
    expect(complete, {**common, "job": job, "epochs": 1000, "exposures": 10_000_000}, "completion")
    basic = {**common, "job": job, "run_id": complete["run_id"]}
    best = read(job_dir / "best.json")
    expect(best, {"job":job, "run_id":basic["run_id"], "release_sha":common["release_sha"],
                  "epoch":complete["best_epoch"], "config_sha256": common["config_sha256"],
                  "best_sha256":complete["best_sha256"]}, "best metadata")
    for name in ("best", "last"):
        file = job_dir / f"{name}.pt"
        check(sha(file) == complete[f"{name}_sha256"], f"{name} bytes do not match completed run")
        packet = torch.load(file, map_location="cpu", weights_only=False)
        expect(packet, basic, name)
        if name == "best":
            expect(packet["state"], {"epoch":complete["best_epoch"]}, "selected checkpoint")
            checkpoint_meta(packet, job, common)
            run_config_sha = packet["run_config_sha256"]
        else:
            expect(packet["state"], {"epoch":1001,"phase":"train","offset":0,"exposures":10_000_000,
                                     "optimizer_steps":complete["optimizer_steps"]}, "final checkpoint")
        check(packet["run_config_sha256"] == run_config_sha, "best/last run configuration differs")
        del packet

    def csv_rows(name):
        with (job_dir / f"{name}_curve.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    train = csv_rows("train")
    check([int(r["epoch"]) for r in train] == list(range(1, 1001)), "missing training epochs")
    check(all(int(r["exposures"]) == 10000 and r["run_id"] == basic["run_id"] for r in train),
          "wrong training curve exposures or run")
    check(sum(int(r["optimizer_steps"]) for r in train) == complete["optimizer_steps"], "wrong optimizer-step count")
    val_curve = csv_rows("val")
    check([int(r["epoch"]) for r in val_curve] == EPOCHS, "incomplete validation curve")
    by_epoch = {int(r["epoch"]):r for r in val_curve}
    val_rows = train_val_manifest(TRAIN_VAL)["val"]
    history, metrics = {}, []
    for path in (job_dir / "validation").glob("*.json"):
        report = read(path)
        epoch = report["epoch"]
        check(epoch in EPOCHS and epoch not in history, f"unscheduled or repeated validation {epoch}")
        expect(report, {**basic, "run_config_sha256":run_config_sha, "manifest_sha256":CONF["manifest_sha256"],
                        "val_count":300, "budget": budget(job, "val")}, "validation")
        rows = report["rows"]
        check(len(rows) == len(val_rows) == 300, "incomplete validation")
        for i, (r, m) in enumerate(zip(rows, val_rows)):
            expect(r, dict(instance_id=m["instance_id"], input_sha256=m["sha256"], seed=5678+i), "validation row")
            check(type(r["feasible"]) is bool, "invalid validation feasibility")
            check((r["distance_m"] is None and not r["feasible"]) or
                  (r["feasible"] and math.isfinite(r["distance_m"]) and r["distance_m"] > 0),
                  "invalid validation distance")
        feasible = sum(r["feasible"] for r in rows)
        mean = math.fsum(r["distance_m"]/1000 for r in rows if r["feasible"])/feasible if feasible else None
        check((mean is None and report["mean_km"] is None) or
              (mean is not None and math.isclose(mean, report["mean_km"], rel_tol=1e-12)), "wrong mean validation km")
        curve = by_epoch[epoch]
        check((mean is None and not curve["mean_km"]) or
              (mean is not None and math.isclose(mean, float(curve["mean_km"]), rel_tol=1e-12)),
              "wrong mean km in validation curve")
        check(feasible == report["feasible"] == int(curve["feasible"]), "validation feasibility disagrees")
        check(curve["run_id"] == basic["run_id"] and curve["checkpoint_sha256"] == report["checkpoint_sha256"],
              "validation curve identifies a different checkpoint")
        history[epoch] = rows
        metrics.append(dict(epoch=epoch, feasible=feasible, sha256=sha(path),
                            checkpoint_sha256=report["checkpoint_sha256"]))
    check(sorted(history) == EPOCHS, "expected exactly twenty fixed validations")
    eligible = {e:rows for e,rows in history.items() if job != "chen-evrptw" or e > CHEN_SOFT_END}
    check(choose_best(eligible)["epoch"] == complete["best_epoch"], "best fails common-feasible selection rule")
    result = dict(**basic, host=OWNER[job], epochs=1000, exposures=10_000_000, run_config_sha256=run_config_sha,
                  optimizer_steps=complete["optimizer_steps"], best_epoch=complete["best_epoch"],
                  best_sha256=complete["best_sha256"], last_sha256=complete["last_sha256"],
                  complete_sha256=sha(job_dir/"complete.json"), train_curve_sha256=sha(job_dir/"train_curve.csv"),
                  val_curve_sha256=sha(job_dir/"val_curve.csv"), validations=sorted(metrics, key=lambda r:r["epoch"]))
    inspect_receipt(result, job, common)
    atomic(out, result)


def validate_gate(gate, common):
    expect(gate, {**common, "tag":TAG, "state":"ready"}, "test gate")
    check(set(gate["checkpoints"]) == set(OWNER), "expected eleven scratch checkpoints")
    check(gate["checkpoints_sha256"] == objsha(gate["checkpoints"]), "checkpoint index digest mismatch")
    for job, receipt in gate["checkpoints"].items():
        inspect_receipt(receipt, job, common)
    return gate


def gate(receipts, out):
    common = identity()
    items = {job:read(receipts / f"{job}.json") for job in OWNER}
    result = validate_gate({**common, "tag":TAG, "state":"ready", "checkpoints":items,
                            "checkpoints_sha256":objsha(items)}, common)
    if out.exists():
        check(read(out) == result, f"existing test gate differs: {out}")
    else:
        atomic(out, result)
    print(f"READY: all eleven scratch selections verified; distribute {out}", flush=True)

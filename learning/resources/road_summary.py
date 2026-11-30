"""Consolidate completed Cus100 road-model receipts without consuming a GPU."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "outputs/cus100-2080ti/road"
PAIRS = [(model, view) for model in ("rrnco", "rrnco-radar") for view in ("cvrp", "vrptw")]
PAIRS += [("matnet-radar", "cvrp")]


def read(path):
    return json.loads(path.read_text())


def validation(path):
    data = read(path)
    rows = data["validation"]
    cases = [c for row in rows for c in row["instances_detail"]]
    assert len({c["city"] for c in cases}) == 10
    assert len({c["instance_id"] for c in cases}) == 10
    if data["model"] != "matnet-radar":
        assert data.get("augmentation_order") == "native reset then dihedral8"
    valid = [c["selected"]["distance_m"] for c in cases if c["selected"]]
    decode = sum(x["rollout_seconds"] for x in rows)
    read_decode = sum(x["seconds"] for x in rows)
    replay = sum(x["replay_seconds"] for x in rows)
    return dict(
        receipt=path.name, load_s=data["load_s"], batch=rows[0]["batch"], attempted=len(cases),
        feasible=len(valid), native_winners_feasible=sum(c["native_winner_feasible"] for c in cases),
        candidates_each=cases[0]["candidate_count"], feasible_candidates=sum(c["feasible_candidates"] for c in cases),
        candidates_total=sum(c["candidate_count"] for c in cases), distance_sum_km=sum(valid)/1000,
        distance_mean_km=sum(valid)/len(valid)/1000, synchronized_decode_s=decode, read_decode_copy_s=read_decode,
        replay_s=replay, e2e_s=read_decode+replay, peak_allocated_mib=max(x["peak_allocated_mib"] for x in rows),
        peak_reserved_mib=max(x["peak_reserved_mib"] for x in rows),
        max_reward_error_m=max(c["max_reward_error_m"] for c in cases),
        extrapolated_300_decode_s=30*decode, extrapolated_300_e2e_s=30*(read_decode+replay),
        cities=[dict(city=c["city"],instance_id=c["instance_id"],distance_m=c["selected"]["distance_m"] if c["selected"] else None) for c in cases])


def training(row):
    result=dict(status=row["status"], microbatch=row["microbatch"], accumulation=row["accumulation"],
                effective_batch=row["effective_batch"], optimizer=row["optimizer"], lr=row["lr"],starts=row["starts"])
    if row["status"] != "ok":
        return dict(**result, error=row.get("error"), timed_completed=len(row["timed"]),
                    warmup_completed="warmup" in row, failed_step_peak=row.get("failed_step_peak"))
    timed=row["timed"]
    assert len(timed)>=2 and all(r["sample_parameter_delta"]>0 for r in timed)
    n=sum(r["instances"] for r in timed)
    seconds=sum(r["seconds"] for r in timed)
    result.update(updates=len(timed),actual_update_s=[r["seconds"] for r in timed],
                mean_update_s=seconds/len(timed),instances_s=n/seconds,extrapolated_gpu_hours_10k=10000*seconds/n/3600,
                peak_allocated_mib=max(r["peak_allocated_mib"] for r in timed),
                peak_reserved_mib=max(r["peak_reserved_mib"] for r in timed),
                peak_reserved_including_warmup_mib=max(r["peak_reserved_mib"] for r in [row["warmup"],*timed]),
                nonzero_parameter_delta=[r["sample_parameter_delta"] for r in timed],
                read_s=sum(r["read_seconds"] for r in timed), extra_audit_s=sum(r["replay_seconds"] for r in timed),
                best_train_native_winner_replay_feasible=sum(c["native_winner_feasible"] for r in timed for c in r["instances_detail"]),
                best_train_native_winner_replay_attempted=n)
    return result


def summarize():
    report=[]
    for model,view in PAIRS:
        prefix=f"{model}-{view}"
        source=read(DIR / f"{prefix}.json")
        paths=list(DIR.glob(f"{prefix}*.json"))
        b1=DIR/f"{prefix}-official-b1.json"
        if not b1.exists():
            b1=DIR/f"{prefix}-val-b1.json"
        b2=DIR/f"{prefix}-official-b2.json" if model!="matnet-radar" else DIR/f"{prefix}.json"
        probe=read(DIR/f"{prefix}-input.json")
        val1,val2=validation(b1),validation(b2)
        # Original survey receipts can include preliminary validation. Only the files above enter result aggregation.
        measured=[]
        for path in sorted(paths):
            d=read(path)
            command=d["command"]
            if "--diagnose" in command or "--compare-logits" in command:
                continue
            for row in d["training"]:
                r=training(row)
                r.update(receipt=path.name,precision="fp32" if model=="matnet-radar" or "--fp32-train" in command else "16-mixed",
                         stable_log="--stable-log" in command,author_trainer="--native-trainer" in command,
                         amp_scale=float(command[command.index("--amp-scale")+1]) if "--amp-scale" in command else 0.5)
                measured.append(r)
        ok=[r for r in measured if r["status"]=="ok"]
        # Prefer verified author effective batch, then choose throughput among tested cases with headroom.
        stable=[r for r in ok if r["peak_reserved_including_warmup_mib"]<9000]
        def pick(rows):
            return max(rows,key=lambda r:(r["effective_batch"]==64,r["effective_batch"],r["instances_s"])) if rows else None
        native=pick([r for r in stable if not r["stable_log"] and (model=="matnet-radar" or r["precision"]=="16-mixed")])
        if model=="matnet-radar":
            direct=pick([r for r in stable if r["author_trainer"]])
            if direct and direct["effective_batch"]==64:
                native=direct
        variant=pick([r for r in stable if r["stable_log"]])
        rec=variant if variant and variant["effective_batch"]==64 else native
        report.append(dict(model=model,view=view,checkpoint=source["checkpoint"],checkpoint_sha256=source["checkpoint_sha256"],
                           gpu_input_audit=prefix+"-input.json",input_instances=probe["gpu_input_fields"],
                           validation_b1=val1,validation_b2=val2,recommended=rec,recommended_native=native,
                           recommended_stable_log_if_approved=variant,measured_training=measured))
    (DIR/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    summarize()

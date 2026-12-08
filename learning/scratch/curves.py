"""Materialize per-epoch series from durable epoch and validation receipts."""
import csv
import io
import json
import math

from learning.campaign.protocol import atomic, read

def summarize_updates(updates):
    def weighted(value_key, weight_key):
        return math.fsum(u[value_key] * u.get(weight_key, len(u["instance_ids"])) for u in updates) / sum(
            u.get(weight_key, len(u["instance_ids"])) for u in updates)
    stages = list(dict.fromkeys(u["stage"] for u in updates))
    result = dict(stage=" -> ".join(stages), loss=weighted("loss", "loss_weight"),
                  reward=weighted("reward", "reward_weight"), learning_rate=updates[0]["learning_rate"],
                  learning_rate_final_update=updates[-1]["learning_rate"],
                  exposures=sum(len(u["instance_ids"]) for u in updates),
                  optimizer_steps=sum(u["optimizer_steps"] for u in updates),
                  trajectories=sum(u["trajectories"] for u in updates),
                  truncated=sum(u["truncated"] for u in updates), effective_batches=len(updates))
    names = sorted({k for u in updates for k in u.get("loss_components", {})})
    for name in names:
        values = [(u["loss_components"][name], u.get("loss_component_weights", {}).get(name, u.get("loss_weight", len(u["instance_ids"]))))
                  for u in updates if name in u.get("loss_components", {})]
        result["component_" + name] = math.fsum(v*w for v,w in values) / sum(w for _,w in values)
    return result

def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buf.getvalue().encode())

def render(folder, job, reward_note):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from textwrap import fill
    train = [read(p) for p in sorted((folder/"epochs").glob("*.json"))]
    validation = [read(p) for p in sorted((folder/"validation").glob("*.json"))]
    val = [{k:r[k] for k in ("epoch","run_id","feasible","val_count","mean_km","checkpoint_sha256","seconds")} for r in validation]
    for kind, data, keys, labels in (
            ("train", train, ["loss","reward"], ["Native training loss", "Raw rollout reward"]),
            ("val", val, ["feasible","mean_km"], ["Replay feasible / 300","Mean feasible road distance (km)"])):
        if not data:
            continue
        write_csv(folder/f"{kind}_curve.csv", data)
        fig, axes = plt.subplots(2,1,figsize=(9,5.8),sharex=True)
        for ax,key,label in zip(axes,keys,labels):
            ax.plot([r["epoch"] for r in data],[float("nan") if r[key] is None else r[key] for r in data],
                    linewidth=1.05,marker="." if kind=="val" or len(data)==1 else None)
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
            if kind=="train":
                for i,r in enumerate(data):
                    if i and r["stage"] != data[i-1]["stage"]:
                        ax.axvline(r["epoch"],ls="--",color="gray",lw=.7)
                        if ax is axes[0]:
                            ax.text(r["epoch"],.95,r["stage"],transform=ax.get_xaxis_transform(),va="top",fontsize=7)
        axes[-1].set_xlabel("Absolute epoch")
        fig.suptitle(job)
        fig.tight_layout(rect=(0,.08,1,.98))
        if kind=="train":
            fig.text(.05,.012,fill(reward_note,110),fontsize=8)
        buf = io.BytesIO()
        fig.savefig(buf,format="png",dpi=115)
        plt.close(fig)
        atomic(folder/f"{kind}_curves.png",buf.getvalue())

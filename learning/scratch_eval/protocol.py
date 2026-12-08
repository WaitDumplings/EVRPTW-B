"""Frozen evaluation identities, manifests and per-host assignments for the scratch campaign."""
from collections import Counter
import gzip
import json
import math

from learning.cus100_test.protocol import atomic, read, sha
from learning.scratch.contract import CONFIG, HOSTS, ROOT, TAG, manifests, object_hash as objsha, release_sha

CONF = read(CONFIG)
FROZEN = ROOT / "releases/cus100-test-v1"
TRAIN_VAL = ROOT / CONF["manifest"]
SPECS = read(FROZEN / "config.json")["jobs"]
OWNER = {job: host for host, jobs in HOSTS.items() for job in jobs}
EPOCHS = CONF["validation_epochs"]
# Epoch 1..50 is the explicitly configured soft stage. All scheduled evaluations run.
CHEN_SOFT_END = CONF["jobs"]["chen-evrptw"]["stages"]["soft"][1]
SPLITS = ("test1", "test2")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def identity():
    return dict(initialization="scratch", release_sha=release_sha(), config_sha256=sha(CONFIG))


def expect(row, fields, label):
    for k, v in fields.items():
        check(type(row.get(k)) == type(v) and row[k] == v, f"{label}: mismatch in {k}")


def hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def checkpoint_meta(pkt, job, common):
    expect(pkt, {**common, "job": job}, "scratch checkpoint")
    check(isinstance(pkt.get("run_id"), str) and bool(pkt["run_id"]), "missing checkpoint run ID")
    check(hex64(pkt.get("run_config_sha256")), "missing checkpoint run configuration digest")
    epoch = pkt["state"]["epoch"]
    check(type(epoch) is int and epoch in EPOCHS, "checkpoint outside scheduled validation epochs")
    expect(pkt["state"], dict(phase="epoch_complete", offset=10000, exposures=epoch*10000), "validation boundary")
    check(type(pkt["state"]["optimizer_steps"]) is int and pkt["state"]["optimizer_steps"] > 0, "missing optimizer updates")
    return dict(job=job, epoch=epoch, run_id=pkt["run_id"], run_config_sha256=pkt["run_config_sha256"], **common)


def train_val_manifest(manifest, data_root=None):
    check(sha(manifest) == CONF["manifest_sha256"], "train/validation manifest differs from frozen release")
    if data_root is not None:
        return manifests(data_root)
    with gzip.open(manifest, "rt") as f:
        return json.load(f)


def test_manifests(data_root=None):
    splits = {}
    for split in SPLITS:
        relative, expected_sha = CONF["test_manifests"][split]
        path = ROOT / relative
        check(sha(path) == expected_sha, f"changed frozen {split} manifest")
        doc = read(path)
        rows = doc["rows"]
        check(len(rows) == len({r["instance_id"] for r in rows}) == 500, f"bad IDs for {split}")
        counts = Counter(r["city"] for r in rows)
        cities_ok = len(counts) == 10 and set(counts.values()) == {50} if split == "test1" else counts == {"jacksonville": 500}
        check(cities_ok, f"wrong city counts for {split}")
        if data_root is not None:
            check(doc["index_sha256"] == sha(data_root / "index.parquet"), "published test data index mismatch")
        for i, row in enumerate(rows):
            expect(row, dict(ordinal=i, seed=5678+i, split=split, n=100), row["instance_id"])
        splits[split] = (rows, sha(path))
    check(not ({r["instance_id"] for r in splits["test1"][0]} & {r["instance_id"] for r in splits["test2"][0]}),
          "test splits overlap")
    return splits


def budget(job, split):
    s = SPECS[job]
    if split == "val" and s["family"] == "ev":
        terran = job == "terran-evrptw"
        return dict(decode="sampling" if terran else "greedy", starts=1, augmentations=1,
                    candidates=100 if terran else 1, max_steps=180 if terran else 666)
    return dict(decode=s["decode"], starts=s["starts"], augmentations=s["augmentations"], candidates=s["attempts"],
                max_steps=444 if s["family"] == "ev" else s["max_steps"])


def valid_time(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0

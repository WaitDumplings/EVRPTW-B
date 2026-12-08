"""Identity and completion checks shared by the one-card release worker."""
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "releases/cus100-test-v1"

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()

def release_head():
    config = read(FREEZE / "config.json")
    head = git("rev-parse", "HEAD")
    if git("rev-parse", "refs/tags/" + config["tag"]) != head or git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Run the frozen tag from a clean checkout; place results outside the checkout or in outputs/.")
    return head

def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)

def check_record(row, identity):
    if any(row.get(k) != v for k, v in identity.items()):
        raise ValueError("record identity does not match the release")
    if row.get("attempts") != identity["expected_attempts"] or type(row.get("feasible_candidates")) is not int:
        raise ValueError("incomplete candidate count")
    if not 0 <= row["feasible_candidates"] <= row["attempts"]:
        raise ValueError("invalid feasible-candidate count")
    if type(row.get("feasible")) is not bool or row["feasible"] != bool(row["feasible_candidates"]):
        raise ValueError("inconsistent feasible status")
    for k in ("inference_s", "replay_s"):
        if not math.isfinite(row[k]) or row[k] < 0:
            raise ValueError(f"invalid timing {k}")
    if not row.get("gpu_uuid") or not row.get("gpu_name"):
        raise ValueError("missing GPU identity")
    if row["feasible"]:
        if not row["routes"] or row["vehicles"] != len(row["routes"]) or not math.isfinite(row["distance_m"]) or row["distance_m"] <= 0:
            raise ValueError("invalid winning route")
    elif row.get("routes") or row.get("distance_m") is not None or row.get("vehicles") is not None:
        raise ValueError("infeasible result contains solution metrics")

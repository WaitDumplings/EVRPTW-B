"""Replay the committed Chicago learning examples with the shared benchmark evaluator."""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from replay import evaluate
from runtime import file_hash, load_view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    args = parser.parse_args()
    digest = file_hash(args.instance)
    views = {}
    directories = (
        ROOT / "examples/learning-chicago",
        ROOT / "learning/ev/examples",
        ROOT / "learning/rf/examples",
        ROOT / "learning/road/receipts",
    )
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            result = json.loads(path.read_text())
            if result["sha256"] != digest:
                raise ValueError(f"{path.name}: input hash mismatch")
            view = result["view"]
            if view not in views:
                views[view] = load_view(args.instance, view)
            task = views[view]
            if task.info["instance_id"] != result["instance_id"]:
                raise ValueError(f"{path.name}: instance ID mismatch")
            replay = evaluate(task, result["routes"])
            distance = result.get("replay", result)["distance_m"]
            if not math.isclose(distance, replay["distance_m"], rel_tol=1e-10):
                raise ValueError(f"{path.name}: distance mismatch")
            print(f"{path.relative_to(ROOT)}  {view}  {replay['distance_m']:.3f} m")


if __name__ == "__main__":
    main()

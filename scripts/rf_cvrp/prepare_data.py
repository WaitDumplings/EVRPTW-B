"""Verify selected EVRPTW-D files offline, or fetch them from the pinned HF revision with --download."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learning.campaign.protocol import digest
from learning.rf_cvrp.data import INDEX_SHA256, REVISION, TRAIN_PER_CITY, _fetch, index_manifest, test_rows


SPLITS = ("train", "val", "test1", "test2")


def prepare(root, size, splits, workers, download):
    if download:
        _fetch(root, "index.parquet", INDEX_SHA256)
    # Checking the index alone keeps test-only preparation independent of train files.
    manifest = index_manifest(root, size)
    selected, summary = [], {}
    for split in splits:
        rows = (manifest[split] if split in ("train", "val")
                else test_rows(root, size, split, manifest["cities"]))
        ids = [r["instance_id"] for r in rows]
        summary[split] = dict(count=len(rows), bytes=sum(r["bytes"] for r in rows),
                              ordered_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        selected.extend(rows)
    if len({r["instance_id"] for r in selected}) != len(selected):
        raise ValueError(f"Duplicate Cus{size} instance IDs")

    def verify(row):
        path = Path(row["path"])
        if download:
            # _fetch checks the SHA of existing files as well as downloaded bytes,
            # and only replaces a mismatched target after validating the new file.
            _fetch(root, row["relative_path"], row["sha256"])
        if path.stat().st_size != row["bytes"] or (not download and digest(path) != row["sha256"]):
            raise ValueError(f"Invalid instance bytes: {path}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(verify, selected), 1):
            if count % 500 == 0 or count == len(selected):
                print(f"Cus{size} verified {count}/{len(selected)}", file=sys.stderr, flush=True)
    return dict(revision=REVISION, index_sha256=INDEX_SHA256,
                train_val_manifest_sha256=manifest["manifest_sha256"], splits=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data", type=Path, required=True, help="Root directory containing index.parquet")
    parser.add_argument("--size", type=int, choices=tuple(TRAIN_PER_CITY), nargs="+", required=True)
    parser.add_argument("--splits", choices=SPLITS, nargs="+", default=["train", "val"],
                        help="Select one or more splits (default train val)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--download", action="store_true",
                        help="Fetch missing or mismatched files from MJayTang/EVRPTW-D")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.data.expanduser().resolve()
    try:
        reports = {size: prepare(root, size, dict.fromkeys(args.splits), args.workers, args.download)
                   for size in dict.fromkeys(args.size)}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()

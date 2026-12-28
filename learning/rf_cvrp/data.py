"""Fetch or verify the pinned, solver-ready Cus500 and Cus1000 subsets of EVRPTW-D."""
import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import pyarrow.parquet as pq

from learning.campaign.protocol import digest


REVISION = "4f76cb71fc8f922ee60809424663e0a9ffe0b664"
INDEX_SHA256 = "ed068dc130dd3cee92215e621c4c137c307ce66dda204b0d4cc248b8dcea9c37"
URL = f"https://huggingface.co/datasets/MJayTang/EVRPTW-D/resolve/{REVISION}"
TRAIN_PER_CITY = {500: 200, 1000: 100}
COLUMNS = ["instance_id", "city", "split", "n", "path", "bytes", "sha256", "solver_input_sha256"]


def index_manifest(root, customers):
    per_city = {"train": TRAIN_PER_CITY[customers], "val": 30}
    index = root / "index.parquet"
    if digest(index) != INDEX_SHA256:
        raise ValueError(f"Unexpected EVRPTW-D index for {REVISION}: {index}")
    table = pq.read_table(
        index, filters=[("n", "=", customers), ("split", "in", list(per_city))],
        columns=COLUMNS,
    )
    rows = table.to_pylist()
    cities = sorted(set(row["city"] for row in rows))
    counts = Counter((row["split"], row["city"]) for row in rows)
    expected = {(split, city): n for split, n in per_city.items() for city in cities}
    if len(cities) != 10 or counts != expected:
        raise ValueError(f"Incomplete Cus{customers} train/val coverage: {counts}")
    if len({row["instance_id"] for row in rows}) != len(rows):
        raise ValueError(f"Repeated Cus{customers} instance ID across train/val")

    # Extend the 80-case probe's within-city hash order and city
    # interleaving to both complete splits, before the per-epoch permutation.
    def order(row):
        return hashlib.sha256(("evb-campaign-v1/" + row["instance_id"]).encode()).digest()

    manifest = dict(revision=REVISION, index_sha256=INDEX_SHA256, cities=cities)
    for split in per_city:
        groups = {city: [] for city in cities}
        for row in rows:
            if row["split"] == split:
                groups[row["city"]].append(row)
        interleaved = zip(*(sorted(group, key=order) for group in groups.values()), strict=True)
        manifest[split] = [row for block in interleaved for row in block]
    # Hash the relative names so a different machine can use another root.
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    for row in rows:
        relative = row["relative_path"] = row["path"]
        expected_path = f"instances/{row['city']}/{row['split']}/Cus{customers}/{row['instance_id']}.parquet"
        if relative != expected_path:
            raise ValueError(f"Invalid Cus{customers} relative path: {relative}")
        row["path"] = str(root / relative)
    return manifest


def test_rows(root, size, split, cities):
    """Use the released test order, independent of the train/val permutation."""
    rows = pq.read_table(
        root / "index.parquet", filters=[("n", "=", size), ("split", "=", split)],
        columns=COLUMNS,
    ).to_pylist()
    expected = {city: 50 for city in cities} if split == "test1" else {"jacksonville": 500}
    if Counter(r["city"] for r in rows) != expected:
        raise ValueError(f"Incomplete Cus{size} {split} coverage")
    rows.sort(key=lambda r: (r["city"], r["instance_id"]))
    for i, row in enumerate(rows):
        relative = f"instances/{row['city']}/{split}/Cus{size}/{row['instance_id']}.parquet"
        if row["path"] != relative:
            raise ValueError(f"Unexpected path for {row['instance_id']}")
        row.update(relative_path=relative, path=str(root / relative), ordinal=i, seed=5678 + i)
    return rows


def manifests(data_root, verify_files=False, *, customers):
    """Read the local manifest without network access or writes."""
    manifest = index_manifest(Path(data_root).resolve(), customers)
    for split in ("train", "val"):
        for row in manifest[split]:
            path = Path(row["path"])
            if path.stat().st_size != row["bytes"] or (verify_files and digest(path) != row["sha256"]):
                raise ValueError(f"Invalid instance bytes: {path}")
    return manifest


def _fetch(root, relative, expected_sha):
    target = root / relative
    if target.is_file() and digest(target) == expected_sha:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        partial = Path(temp) / "download"
        for attempt in range(6):
            delay = 2 ** attempt
            try:
                with urlopen(f"{URL}/{relative}", timeout=90) as response, partial.open("wb") as stream:
                    while block := response.read(1024 * 1024):
                        stream.write(block)
                if digest(partial) != expected_sha:
                    raise ValueError(f"Downloaded SHA-256 mismatch for {relative}")
                partial.replace(target)
                return
            except (URLError, HTTPException, ConnectionError, TimeoutError, ValueError) as error:
                if attempt == 5:
                    raise
                if isinstance(error, HTTPError):
                    if error.code not in (408, 429) and error.code < 500:
                        raise
                    retry = error.headers.get("Retry-After", "")
                    if retry.isdigit():
                        delay = max(delay, int(retry))
                time.sleep(delay)


def download(data_root, workers, *, customers):
    root = Path(data_root).resolve()
    _fetch(root, "index.parquet", INDEX_SHA256)
    manifest = index_manifest(root, customers)
    rows = manifest["train"] + manifest["val"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(_fetch, root, row["relative_path"], row["sha256"]) for row in rows]
        try:
            for count, future in enumerate(as_completed(pending), 1):
                future.result()
                if count % 100 == 0:
                    print(f"Verified {count}/{len(rows)} instances", flush=True)
        finally:
            for future in pending:
                future.cancel()
    return manifest


def main(customers):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true", help="Check SHA-256 of all files offline")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.verify_only:
        manifest = manifests(args.data, verify_files=True, customers=customers)
    else:
        manifest = download(args.data, args.workers, customers=customers)
    print(json.dumps(dict(revision=REVISION, manifest_sha256=manifest["manifest_sha256"],
                          train=len(manifest["train"]), val=len(manifest["val"]))))

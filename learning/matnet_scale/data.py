"""Read-only, portable MatNet train/validation manifests for Cus100/500/1000.

``prepare`` hashes every selected instance once; it never reads a test instance.
``load_manifest`` checks the frozen index and all manifest rows without decoding
instance matrices. A manifest contains relative paths so the dataset can move.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import tempfile
import time

DATASET_REPO = "MJayTang/EVRPTW-D"
DATASET_REVISION = "4f76cb71fc8f922ee60809424663e0a9ffe0b664"
INDEX_SHA256 = "ed068dc130dd3cee92215e621c4c137c307ce66dda204b0d4cc248b8dcea9c37"
INSTANCE_SCHEMA = "evrptwd_solver_instance_v2"
MANIFEST_SCHEMA = "evb-matnet-scale-training-manifest-v1"
VERIFICATION_SCHEMA = "evb-matnet-scale-data-verification-v1"
CITIES = ("chicago", "dallas", "fort-worth", "houston", "los-angeles", "new-york",
          "philadelphia", "phoenix", "san-antonio", "san-diego")
TRAIN_PER_CITY = {100: 1000, 500: 200, 1000: 100}
CS_BUDGET = {100: 10, 500: 30, 1000: 40}
VAL_PER_CITY = 30
MATRIX_COLUMNS = ("shortest_distance_m", "shortest_distance_time_s", "fastest_time_distance_m", "fastest_time_s")
INDEX_COLUMNS = ("city", "split", "n", "cs_budget", "instance_id", "path", "bytes", "sha256",
                 "content_sha256", "solver_input_sha256")
REQUIRED_COLUMNS = {"instance_id", "node_idx", "location_id", "type", "lon", "lat", "demand_cm3",
                    "ready_s", "due_s", "service_s", "charge_kw", *MATRIX_COLUMNS}
ORDER_RULES = dict(within_city_order="sha256('evb-campaign-v1/' + instance_id).digest()",
                   split_order="interleave cities alphabetically at each within-city ordinal",
                   epoch_order="random.Random(f'evb-v1/1234/{epoch}').shuffle(indices)")


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _customers(value: int) -> int:
    if type(value) is not int or value not in TRAIN_PER_CITY:
        raise ValueError("customers must be one of 100, 500, 1000")
    return value


def _digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def epoch_indices(count: int, epoch: int, seed: int = 1234) -> list[int]:
    """Absolute-epoch shuffle, independent of policy and validation RNGs."""
    if type(count) is not int or count < 1 or type(epoch) is not int or epoch < 1 or type(seed) is not int:
        raise ValueError("count/epoch must be positive integers and seed must be an integer")
    result = list(range(count))
    random.Random(f"evb-v1/{seed}/{epoch}").shuffle(result)
    return result


def _relative_path(row: dict, split: str, customers: int) -> str:
    identity, city = row.get("instance_id"), row.get("city")
    if (not isinstance(identity, str) or len(identity) != 24
            or any(c not in "0123456789abcdef" for c in identity) or city not in CITIES):
        raise ValueError("invalid instance identity/city")
    value = row.get("relative_path", row.get("path"))
    expected = f"instances/{city}/{split}/Cus{customers}/{identity}.parquet"
    if (not isinstance(value, str) or value != expected or PurePosixPath(value).is_absolute()
            or ".." in PurePosixPath(value).parts):
        raise ValueError(f"invalid relative instance path: {value!r}")
    return value


def _runtime_path(data_root: Path, relative: str) -> Path:
    root = Path(data_root).resolve(strict=True)
    path = root / relative
    if not path.resolve(strict=False).is_relative_to(root):
        raise ValueError("instance path escapes the data root")
    return path


def _ordered_rows(rows: list[dict], split: str, customers: int) -> list[dict]:
    customers = _customers(customers)
    if split not in ("train", "val"):
        raise ValueError("only train and val are accepted")
    per_city = TRAIN_PER_CITY[customers] if split == "train" else VAL_PER_CITY
    if len(rows) != len(CITIES) * per_city:
        raise ValueError(f"wrong {split} count: {len(rows)}")
    groups = {city: [] for city in CITIES}
    identities, paths = set(), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("instance row must be an object")
        if row.get("split") != split or type(row.get("n")) is not int or row["n"] != customers:
            raise ValueError("manifest contains the wrong split or customer count")
        relative = _relative_path(row, split, customers)
        if row["instance_id"] in identities or relative in paths:
            raise ValueError("duplicate instance ID or path")
        identities.add(row["instance_id"])
        paths.add(relative)
        for field in ("sha256", "content_sha256", "solver_input_sha256"):
            if not _digest(row.get(field)):
                raise ValueError(f"invalid {field} for {row['instance_id']}")
        if type(row.get("bytes")) is not int or row["bytes"] <= 0:
            raise ValueError("invalid instance byte count")
        if type(row.get("cs_budget")) is not int or row["cs_budget"] != CS_BUDGET[customers]:
            raise ValueError(f"Cus{customers} requires the published {CS_BUDGET[customers]} charging stations")
        normalized = {key: row[key] for key in ("instance_id", "city", "split", "n", "cs_budget", "bytes",
                                                 "sha256", "content_sha256", "solver_input_sha256")}
        normalized["relative_path"] = relative
        groups[row["city"]].append(normalized)
    for city, values in groups.items():
        if len(values) != per_city:
            raise ValueError(f"wrong {split} count for {city}: {len(values)}")
        values.sort(key=lambda row: (hashlib.sha256(("evb-campaign-v1/" + row["instance_id"]).encode()).digest(),
                                     row["instance_id"]))
    result = [groups[city][i] for i in range(per_city) for city in CITIES]
    for ordinal, row in enumerate(result):
        row["ordinal"] = ordinal
        if split == "val":
            row["seed"] = 5678 + ordinal
    return result


def _document(customers: int, rows: dict) -> dict:
    return dict(schema=MANIFEST_SCHEMA, dataset_repo=DATASET_REPO, dataset_revision=DATASET_REVISION,
                index_sha256=INDEX_SHA256, instance_schema=INSTANCE_SCHEMA, customers=customers,
                cs_budget=CS_BUDGET[customers], raw_node_count=customers + CS_BUDGET[customers] + 1,
                train_seed=1234, val_seed=5678, cities=list(CITIES),
                train_count=TRAIN_PER_CITY[customers] * len(CITIES), val_count=VAL_PER_CITY * len(CITIES),
                **ORDER_RULES, train=rows["train"], val=rows["val"])


def _validate_document(doc: dict, customers: int | None = None) -> None:
    if not isinstance(doc, dict):
        raise ValueError("manifest must be an object")
    actual = _customers(doc.get("customers"))
    if customers is not None and _customers(customers) != actual:
        raise ValueError("manifest customer count differs from requested scale")
    expected = _document(actual, {"train": [], "val": []})
    if set(doc) != set(expected):
        raise ValueError("manifest fields differ from the train/val-only protocol")
    for key, value in expected.items():
        if key in ("train", "val"):
            continue
        if type(doc.get(key)) is not type(value) or doc[key] != value:
            raise ValueError("manifest identity differs: " + key)
    identities = []
    for split in ("train", "val"):
        if not isinstance(doc.get(split), list):
            raise ValueError("manifest has no " + split)
        if any(not isinstance(row, dict) or type(row.get("ordinal")) is not int
               or (split == "val" and type(row.get("seed")) is not int) for row in doc[split]):
            raise ValueError("ordinal and validation seeds must be integers")
        canonical = _ordered_rows(doc[split], split, actual)
        if doc[split] != canonical:
            raise ValueError(f"{split} rows, order, ordinal, validation seeds, or fields differ from the frozen protocol")
        identities.extend(row["instance_id"] for row in canonical)
    if len(identities) != len(set(identities)):
        raise ValueError("train/val instance IDs overlap")


def _index_rows(data_root: Path, customers: int) -> dict:
    """Select only the requested scale's train/val index rows, never test files."""
    import pyarrow.parquet as pq

    customers = _customers(customers)
    index = Path(data_root) / "index.parquet"
    if sha256_file(index) != INDEX_SHA256:
        raise ValueError("index SHA-256 differs from the fixed published revision")
    raw_rows = pq.read_table(index, columns=list(INDEX_COLUMNS),
                             filters=[("n", "=", customers), ("split", "in", ["train", "val"])],
                             use_threads=False).to_pylist()
    rows = {split: _ordered_rows([row for row in raw_rows if row["split"] == split], split, customers)
            for split in ("train", "val")}
    identities = [row["instance_id"] for split in ("train", "val") for row in rows[split]]
    if len(identities) != len(set(identities)):
        raise ValueError("train/val instance IDs overlap in the fixed index")
    if sha256_file(index) != INDEX_SHA256:
        raise ValueError("index changed during selection")
    return rows


def load_manifest(path: Path, data_root: Path, customers: int | None = None) -> dict:
    """Check the frozen document/index and add runtime absolute instance paths.

    Full file hashes and v2 metadata are verified by ``prepare``. Loading checks
    every row against the immutable index, plus the SHA sidecar when supplied.
    It does not rehash or decode the instance files on every training launch.
    """
    path = Path(path)
    raw = path.read_bytes()
    doc = json.loads(raw)
    _validate_document(doc, customers)
    digest = hashlib.sha256(raw).hexdigest()
    sidecar = Path(str(path) + ".sha256")
    if sidecar.exists() and sidecar.read_text(encoding="ascii") != f"{digest}  {path.name}\n":
        raise ValueError("manifest SHA-256 sidecar differs")
    root = Path(data_root).resolve(strict=True)
    indexed = _index_rows(root, doc["customers"])
    for split in ("train", "val"):
        if doc[split] != indexed[split]:
            raise ValueError(f"{split} manifest rows differ from the fixed index")
    result = {**doc, "manifest_sha256": digest}
    for split in ("train", "val"):
        result[split] = [{**row, "path": str(_runtime_path(root, row["relative_path"]))} for row in doc[split]]
    return result


def _verify_instance(row: dict, data_root: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    customers = _customers(row.get("n"))
    stations = CS_BUDGET[customers]
    node_count = customers + stations + 1
    if row.get("split") not in ("train", "val"):
        raise ValueError("only train and val instances may be verified")
    relative = _relative_path(row, row["split"], customers)
    if type(row.get("cs_budget")) is not int or row["cs_budget"] != stations:
        raise ValueError("charging-station budget differs from the fixed scale")
    path = _runtime_path(data_root, relative)
    before = path.stat()
    if before.st_size != row["bytes"]:
        raise ValueError("byte count differs from index")
    actual_sha = sha256_file(path)
    if actual_sha != row["sha256"]:
        raise ValueError("file SHA-256 differs from index")
    parquet = pq.ParquetFile(path)
    try:
        schema = parquet.schema_arrow
        if not REQUIRED_COLUMNS.issubset(schema.names) or len(schema.names) != len(set(schema.names)):
            raise ValueError("missing or duplicate v2 solver-instance columns")
        if not pa.types.is_integer(schema.field("node_idx").type):
            raise ValueError("node_idx must use an integer column")
        metadata = (schema.metadata or {}).get(b"evrptwd.instance")
        if metadata is None:
            raise ValueError("missing evrptwd.instance metadata")
        payload = json.loads(metadata)
        if payload.get("schema") != INSTANCE_SCHEMA:
            raise ValueError("instance is not evrptwd_solver_instance_v2")
        if payload.get("content_sha256") != row["content_sha256"]:
            raise ValueError("content SHA metadata differs from index")
        info = payload.get("payload", {}).get("instance", {})
        for key, wanted in (("instance_id", row["instance_id"]), ("city", row["city"]),
                            ("split", row["split"]), ("customer_count", customers),
                            ("station_count", stations), ("node_count", node_count)):
            if type(info.get(key)) is not type(wanted) or info[key] != wanted:
                raise ValueError("v2 metadata differs: " + key)
        if parquet.metadata.num_rows != node_count:
            raise ValueError("wrong v2 node count")
        for name in MATRIX_COLUMNS:
            field = schema.field(name)
            if not pa.types.is_list(field.type) or not pa.types.is_float64(field.type.value_type):
                raise ValueError("wrong matrix column type: " + name)
            leaves = [i for i in range(len(parquet.schema))
                      if parquet.schema.column(i).path.split(".", 1)[0] == name]
            if len(leaves) != 1:
                raise ValueError("wrong matrix leaf geometry: " + name)
            for group in range(parquet.num_row_groups):
                rg = parquet.metadata.row_group(group)
                column = rg.column(leaves[0])
                if column.num_values != rg.num_rows * node_count:
                    raise ValueError("wrong matrix element count in footer: " + name)
                if column.statistics is not None and column.statistics.null_count not in (None, 0):
                    raise ValueError("null matrix elements in footer: " + name)
        # Full immutable file bytes are hashed above; decode only tiny identity
        # columns. Matrix payloads remain compressed and are never materialized.
        nodes = parquet.read(columns=["instance_id", "node_idx", "type"], use_threads=False)
        if nodes["node_idx"].to_pylist() != list(range(node_count)):
            raise ValueError("source node_idx is not the complete contiguous published order")
        if set(nodes["instance_id"].to_pylist()) != {row["instance_id"]}:
            raise ValueError("node instance IDs differ")
        if nodes["type"].to_pylist() != ["depot"] + ["customer"] * customers + ["charging"] * stations:
            raise ValueError("node types/order differ from the published depot/customer/charging order")
    finally:
        parquet.close()
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("instance changed during verification")
    return dict(instance_id=row["instance_id"], relative_path=relative, split=row["split"], city=row["city"],
                bytes=before.st_size, sha256=actual_sha, schema=INSTANCE_SCHEMA, node_count=node_count,
                content_sha256_metadata_matches_index=True)


def _write_new(path: Path, raw: bytes) -> None:
    """Atomically create a new artifact; never replace any existing path."""
    if os.path.lexists(path):
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def prepare(data_root: Path, customers: int, out_path: Path, workers: int = 4) -> dict:
    """Verify train/val and create manifest, ``.sha256``, ``.verification.json``.

    Existing artifacts are refused. Outputs must be outside the read-only data
    root. A failed instance check creates only the failure verification report.
    """
    started = time.perf_counter()
    customers = _customers(customers)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    root = Path(data_root).resolve(strict=True)
    target = Path(out_path).absolute()
    targets = [target, Path(str(target) + ".sha256"), Path(str(target) + ".verification.json")]
    if any(path.resolve(strict=False).is_relative_to(root) for path in targets):
        raise ValueError("preparation outputs must be outside the read-only data root")
    if any(os.path.lexists(path) for path in targets):
        raise FileExistsError("data preparation output exists; retain it and choose a new output path")
    rows = _index_rows(root, customers)
    doc = _document(customers, rows)
    _validate_document(doc, customers)
    target.parent.mkdir(parents=True, exist_ok=True)
    all_rows = rows["train"] + rows["val"]
    verified, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_verify_instance, row, root): row for row in all_rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                verified.append(future.result())
            except Exception as error:
                failures.append(dict(instance_id=row["instance_id"], relative_path=row["relative_path"],
                                     error=type(error).__name__ + ": " + str(error)))
    if sha256_file(root / "index.parquet") != INDEX_SHA256:
        failures.append(dict(relative_path="index.parquet", error="index changed during preparation"))
    report = dict(schema=VERIFICATION_SCHEMA, at_utc=datetime.now(timezone.utc).isoformat(),
                  status="failed" if failures else "passed", read_only_data=True, customers=customers,
                  cs_budget=CS_BUDGET[customers], raw_node_count=customers + CS_BUDGET[customers] + 1,
                  dataset_repo=DATASET_REPO, dataset_revision=DATASET_REVISION, index_sha256=INDEX_SHA256,
                  checked_files=len(all_rows), verified_files=len(verified),
                  missing_or_mismatched_files=len(failures), bytes_verified=sum(row["bytes"] for row in verified),
                  schema_counts=dict(Counter(row["schema"] for row in verified)),
                  train_city_counts=dict(Counter(row["city"] for row in rows["train"])),
                  val_city_counts=dict(Counter(row["city"] for row in rows["val"])),
                  solver_input_sha256_scope="preserved from fixed index, not reconstructed by this preparation",
                  content_sha256_scope="metadata equals fixed index; full file SHA-256 independently verified",
                  matrix_verification_scope="full file SHA-256, v2 list<float64> schema and footer dimensions; no matrix decode",
                  failures=sorted(failures, key=lambda row: row["relative_path"]),
                  files=sorted(verified, key=lambda row: row["relative_path"]))
    if not failures:
        content = (json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
        digest = hashlib.sha256(content).hexdigest()
        _write_new(targets[0], content)
        _write_new(targets[1], f"{digest}  {target.name}\n".encode())
        report.update(manifest_path=str(target), manifest_sha256=digest)
    report["elapsed_s"] = time.perf_counter() - started
    _write_new(targets[2], (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())
    if failures:
        raise ValueError(f"{len(failures)} instance/index checks failed; see {targets[2]}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    command = commands.add_parser("prepare")
    command.add_argument("--data-root", required=True, type=Path)
    command.add_argument("--customers", required=True, type=int, choices=sorted(TRAIN_PER_CITY))
    command.add_argument("--out-path", required=True, type=Path)
    command.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = prepare(args.data_root, args.customers, args.out_path, args.workers)
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

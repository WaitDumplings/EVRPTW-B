"""CVRP projection for the frozen EVRPTW-D portable Parquet schema."""
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


CVRP_FIELDS = ["instance_id", "node_idx", "location_id", "type", "lon", "lat", "demand_cm3"]
NODE_FIELDS = CVRP_FIELDS + ["ready_s", "due_s", "service_s", "charge_kw"]
DISTANCE = "shortest_distance_m"


@dataclass
class CvrpTask:
    info: dict
    nodes: pa.Table
    matrices: dict


def _digest(value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _vehicle(profile):
    rules = profile["route_rules"]
    cvrp_rules = ["start_at_depot", "return_to_same_depot", "serve_each_customer_once",
                  "single_trip_per_vehicle", "split_delivery_allowed"]
    return json.dumps({
        "cargo_capacity_cm3": profile["cargo_capacity_cm3"],
        "fleet_size": profile["fleet_size"],
        "route_rules": {key: rules[key] for key in cvrp_rules},
    }, sort_keys=True)


def read_instance(path, problem, *, customers):
    if problem != "cvrp":
        raise ValueError("RF-TE supports only the CVRP view")
    with pq.ParquetFile(path) as source:
        header = json.loads(source.schema_arrow.metadata[b"evrptwd.instance"])
        payload = header["payload"]
        if header["schema"] != "evrptwd_solver_instance_v2" or _digest(payload) != header["content_sha256"]:
            raise ValueError(f"Unexpected EVRPTW-D schema or footer checksum in {path}")
        info = payload["instance"]
        if info["problem_type"] != "evrptw" or info["customer_count"] != customers:
            raise ValueError(f"Expected a portable Cus{customers} instance in {path}")
        city = payload["cle"]
        if info["city"] != city["city"] or info["source_shared_sha256"] != city["shared_sha256"]:
            raise ValueError(f"Inconsistent source city in {path}")
        table = source.read(columns=NODE_FIELDS + [DISTANCE])

    # The offsets of the nested distance values are original node IDs. Only
    # the physical order of the origin rows can differ from this logical order.
    n = info["node_count"]
    expected_order = list(range(n))
    if table["node_idx"].to_pylist() != expected_order:
        table = table.sort_by("node_idx")
    nodes = table.select(NODE_FIELDS)
    kept = info["customer_count"] + 1
    expected_roles = ["depot"] + ["customer"] * (kept - 1) + ["charging"] * info["station_count"]
    if (nodes["node_idx"].to_pylist() != expected_order
            or nodes["type"].to_pylist() != expected_roles
            or set(nodes["instance_id"].to_pylist()) != {info["instance_id"]}
            or nodes["location_id"][0].as_py() != info["depot_id"]
            or _digest(nodes.to_pylist()) != info["nodes_sha256"]):
        raise ValueError(f"Node identity or checksum mismatch in {path}")

    rows = table[DISTANCE].combine_chunks()
    if (rows.type != pa.list_(pa.float64()) or rows.null_count or rows.values.null_count
            or np.any(np.diff(rows.offsets.to_numpy()) != n)):
        raise ValueError(f"Expected a dense float64 distance matrix in {path}")
    metres = rows.flatten().to_numpy().reshape(n, n)
    if (hashlib.sha256(metres).hexdigest() != json.loads(info["matrix_sha256_json"])[DISTANCE]
            or not np.isfinite(metres).all() or (metres < 0).any() or metres.diagonal().any()):
        raise ValueError(f"Invalid directed distances in {path}")

    # Depot and customers precede the charging stations. Preserve original IDs,
    # direction and float64 precision while excluding the EV charging stations.
    projected = nodes.slice(0, kept).select(CVRP_FIELDS)
    road = np.ascontiguousarray(metres[:kept, :kept])
    metadata = dict(info, problem_type="cvrp", node_count=kept, station_count=0,
                    vehicle_json=_vehicle(json.loads(info["vehicle_json"])),
                    nodes_sha256=_digest(projected.to_pylist()),
                    matrix_sha256_json=json.dumps({DISTANCE: hashlib.sha256(road).hexdigest()}))
    return CvrpTask(metadata, projected, {DISTANCE: road})

# EVRPTW-B CPU solver integration guide

This guide defines the initial integration task for a coding agent. Use the same Chicago Cus100 Parquet file for every CPU solver in the table below. Adapt the solver, run it and replay its routes in the specified order. Deliver reproducible code and individual results. Test each solver and view on this one instance with a **60-second** limit per run. Stop after the acceptance tests. Batch evaluation is a separate task.

## 1. Timing and parallelism

| Setting | Integration test | Formal evaluation |
| --- | --- | --- |
| Scope | The same Chicago Cus100 instance, one combination at a time | CVRP, VRPTW and EVRPTW with the same budget at every size |
| Per run | 1 physical core, 1 solver thread, 60 seconds of wall time | 1 physical core, 1 solver thread, 1,800 seconds of wall time |
| Records | Time to first feasible solution and best feasible routes within 60 seconds | Best feasible solution so far at 60, 300, 600, 900, 1200, 1500 and 1800 seconds of a single run |
| Concurrent jobs | Complete each combination before starting the next | Parallelize across instances. With 25 available physical cores and sufficient memory, run 25 single-core jobs. |

For heuristics, start a monotonic wall clock when the adapter receives the shared instance. Count matrix conversion, initial solution construction and search. For Gurobi, start the budget after building and updating the model. Record construction time separately and include the MIP start and optimization in the budget. Pass the remaining time to the solver and enforce the same deadline in the runner. After search, independently replay timestamped events. Save the best routes and distances at 60, 300, 600, 900, 1200, 1500 and 1800 seconds, plus Gurobi's current bounds. Time downloads, installation, compilation and replay separately. Set `Threads=1` for Gurobi and limit implicitly parallel math libraries to one thread. Solvers may finish early. Fix and record the search seed for every run.

## 2. Original reference instance

The original brief used a different input from the [published Chicago example](examples/chicago-cus100/README.md). To reproduce the published runs, use the [README input and checksums](README.md#reference-input). For the original task, supply `chicago-cus100-review.zip` or the single Parquet file inside it. The instance ID is `7e21cd8cd93f6dfcd657ca02` and the file's SHA-256 digest is `93b3344800a6c6ed37cdf736e18cff3b693efbb52f94a31ef480e77ce63f5f40`. The Parquet file sits at the root of the outer ZIP. The nested `instance0001.evrp.zip` is a generator archive. Use the existing Parquet file without rebuilding the city CLE or rerunning Stage 1 or Stage 2.

Obtain the reader outside the integration project. Run this example from the reader repository root with `INPUT` set to the absolute path of the supplied Parquet file. Select the view directly with `instance_file.read_instance`. [EVRPTW-D-HF](https://github.com/WaitDumplings/EVRPTW-D-HF) · [Reader](https://github.com/WaitDumplings/EVRPTW-D-HF/blob/main/instance_file.py)

```bash
git clone https://github.com/WaitDumplings/EVRPTW-D-HF.git
cd EVRPTW-D-HF
python -m pip install numpy pyarrow
INPUT=/absolute/path/to/7e21cd8cd93f6dfcd657ca02.parquet
python - "$INPUT" <<'PY'
import json
import sys
from instance_file import read_instance

for view in ("cvrp", "vrptw", "evrptw"):
    task = read_instance(sys.argv[1], view)
    vehicle = json.loads(task.info["vehicle_json"])
    print(view, task.info["instance_id"], task.nodes.num_rows,
          list(task.matrices), vehicle["cargo_capacity_cm3"])
PY
```

| View | Reference input | Rules for solving and independent replay |
| --- | --- | --- |
| CVRP | 1 depot and 100 customers, 101 × 101 directed distance matrix | Start and end at the same depot. Serve each customer exactly once, deliver each order in full, use one trip per vehicle and respect vehicle capacity. |
| VRPTW | Same nodes, 101 × 101 directed distance and time matrices | Add service times, hard windows on service start and a depot shift for return. Early arrivals can wait. Both window endpoints are inclusive. |
| EVRPTW | Add 10 charging stations (CS) for 111 nodes and four 111 × 111 matrices | Apply VRPTW rules, update battery charge on each arc, preserve the reserve on arrival and recharge linearly to full at each station's effective power. Stations may be revisited. Use the depot only at the start and end. |

All three views minimize total directed road distance. Score routes using the original float64 values in meters from `shortest_distance_m[i,j]`. For VRPTW and EVRPTW, use `shortest_distance_time_s[i,j]` along the **same shortest-distance path**. The EV file also includes a fastest-path pair, but this test uses the shortest-distance pair. Demand and capacity use cm³. Time is in seconds since local midnight. Read vehicle parameters from `vehicle_json`. Arc energy equals distance in meters divided by 1,000 and multiplied by `specific_energy_kwh_per_km`. Charging takes `3600 × energy added (kWh) / charge_kw` seconds, where `charge_kw` already represents effective power. There is no hard fleet limit. Interfaces requiring a fleet size can use the customer count as a nonbinding upper bound. Set fixed vehicle costs to zero and choose solutions by total distance. Record scaling factors for integer interfaces and replay with the original matrices and node attributes. [Data format and fields](https://github.com/WaitDumplings/EVRPTW-D-HF/blob/main/docs/OUTPUT.md)

## 3. Source repositories and run order

Run each view listed in a row once. The full suite covers **9 heuristic runs and 3 exact model runs**. Implement shared input and route replay first, then proceed in table order. Record the commit or release actually used.

| Order | Solver | Views to run | Source and integration details |
| --- | --- | --- | --- |
| 1 | OR-Tools GLS | CVRP, VRPTW | Use `GUIDED_LOCAL_SEARCH` in the Routing Solver. Register distance cost and time propagation separately. Include service duration in time propagation. [google/or-tools](https://github.com/google/or-tools) |
| 2 | HGS-CVRP | CVRP | Use the explicit directed distance matrix interface. Supply coordinates for the spatial information the interface requires and take arc costs from the instance. [Upstream repository](https://github.com/vidalt/HGS-CVRP) |
| 3 | PyVRP-ILS | CVRP, VRPTW | Use v0.14.0. Supply distances and, where needed, travel times in each direction. [PyVRP v0.14.0](https://github.com/PyVRP/PyVRP/releases/tag/v0.14.0) |
| 4 | PyVRP-HGS | VRPTW | Load v0.9.0 in a separate environment and reuse the original VRPTW input. [PyVRP v0.9.0 search entry point](https://github.com/PyVRP/PyVRP/blob/v0.9.0/pyvrp/solve.py) |
| 5 | VNS/TS | EVRPTW | Run the bundled single-threaded C++17 implementation with a monotonic deadline. Read improving routes from the event file. [C++ source](adapters/vns_ts_cpp/vns_ts.cpp) · [Method and reproduction guide](adapters/vns_ts_cpp/README.md) |
| 6 | RoutingBlocks EVRPTW-ALNS | EVRPTW | Use the full `examples/evrptw` implementation or the group's existing adaptation. The upstream example allows partial charging. Prefer the existing resource calculations for full charging at station-specific power. [Framework and complete example](https://github.com/tumBAIS/RoutingBlocks/tree/main/examples/evrptw) |
| 7 | HMA | EVRPTW | Use the authors' C++ search and charging station insertion code, preferably through the group's road network adapter. Verify the active distance objective, full recharging and station-specific power. The original problem permits partial charging and simultaneous pickup and delivery. [0SliverBullet/EVRP-TW-SPD-HMA](https://github.com/0SliverBullet/EVRP-TW-SPD-HMA) |
| 8 | Gurobi MILP | CVRP, VRPTW, EVRPTW | Use the group's existing models. Apply capacity and routing constraints for CVRP, add time constraints for VRPTW, then add energy and stations for EVRPTW. Use a valid local or server license. Record status, feasible solutions and available bounds. [Exact model entry point](https://github.com/WaitDumplings/EVRPTW_DB_ICLR/blob/09ffe9dba09f9c21c70be3590e721b0a605ffec4/EVRPTW_Benchmark/Exact/Gurobi_Solver/run_gurobi.py) |

The group's Gurobi models and shared resource code are available at commit `09ffe9dba09f9c21c70be3590e721b0a605ffec4` of `https://github.com/WaitDumplings/EVRPTW_DB_ICLR.git`. The table points to upstream HMA and RoutingBlocks sources. If the group's earlier benchmark resource evaluator is available locally, record its origin and any changes. Limit adaptations to input, objective and resource interfaces, time limits, logging and route export. Preserve existing search and charging decisions. If a solver needs a new search or charging algorithm, document the gap and the relevant source location, then continue with the other integrations.

The earlier Gurobi EV model limits the number of copies per physical station. Routes that pass replay on the original instance give feasible upper bounds. When using this restriction, record the copy count and label any model lower bound or optimality claim as applying to the restricted model. The 60-second acceptance test requires a feasible solution. Report optimality certificates separately.

## 4. Acceptance criteria and deliverables

1. Provide a ready-to-run command for each adapter with input Parquet, view, time limit, thread count and output directory. Return complete node sequences for all vehicles using the source `node_idx`, including the depot and every CS visit. Map reordered solver indices back to the input.
2. Mark a view as **passed** only if the solver returns routes within 60 seconds and they pass independent replay. Recompute total meters and check customer coverage, capacity and any time or energy constraints. A feasible solution may require no charging. In that case, separately test arc energy, charging duration and departure charge using a real arc and station from the instance. Distinguish this probe from the solver result.
3. Correct any input, indexing, unit or timing errors and retry on the same instance with the same seed and 60-second limit. Record timeouts without feasible solutions, missing licenses, protocol incompatibilities and replay failures separately. Diagnose each issue, continue with independent combinations and revisit recoverable failures. Preserve actual outcomes and the relevant logs.
4. Deliver the updated code, commands, routes and replay results for each combination and a **12-row summary table**. Include the view, solver and version, status, wall time in seconds, time to first feasible solution, replay distance in meters, vehicle count, charging visits for EVs and either the failure reason or result file. Include applicable model bounds and termination status for exact methods. Record instance ID, input hash and actual thread count. Close the integration task with the number of passes and outstanding issues.

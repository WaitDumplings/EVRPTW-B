# Chicago Cus100 single-instance results

All 12 combinations used the same Cus100 instance from the Chicago training set with a 60-second budget per run. The best routes in the table passed independent replay. Each run used 1 physical core, 1 solver thread and search seed `20261103`.

The instance ID is `626c1a86d16d7c06ab213f62` and the Parquet SHA-256 digest is `7b9061e7ff08e1de2567c24a6b41d10a28ea6adb2c582418b09fd3ceb4aa4b91`. Routes retain the original `node_idx` values. Distances are in meters from the original directed shortest-path matrix.

EVRPTW-D generated the acceptance data. The road network and mapped facilities come from © OpenStreetMap contributors via Geofabrik. The order model uses data from the Amazon Last Mile Routing Research Challenge (CC BY-NC 4.0). [Pinned sources and attribution](https://github.com/WaitDumplings/EVRPTW-D-HF/blob/e2cf4825dd6a7c4ecd2cf88bef6cb206908ae50e/NOTICE.md)

Times in this table start when the adapter receives the instance. The [full-precision CSV](summary.csv) includes versions, time to first feasible and best solutions, independent replay time, and bounds and final status for exact models.

| Solver | View | First feasible (s) | Wall time (s) | Replay distance (m) | Vehicles | Station visits | Records |
|---|---|---:|---:|---:|---:|---:|---|
| OR-Tools GLS | CVRP | 0.065 | 59.221 | 42,764.690 | 1 | — | [Routes](01-ortools-cvrp/routes.json) · [Replay](01-ortools-cvrp/replay.json) |
| OR-Tools GLS | VRPTW | 0.072 | 59.220 | 42,764.690 | 1 | — | [Routes](02-ortools-vrptw/routes.json) · [Replay](02-ortools-vrptw/replay.json) |
| HGS-CVRP | CVRP | 0.010 | 59.300 | 42,224.139 | 1 | — | [Routes](03-hgs-cvrp/routes.json) · [Replay](03-hgs-cvrp/replay.json) |
| PyVRP-ILS | CVRP | 0.052 | 59.301 | 42,224.139 | 1 | — | [Routes](04-pyvrp-ils-cvrp/routes.json) · [Replay](04-pyvrp-ils-cvrp/replay.json) |
| PyVRP-ILS | VRPTW | 0.053 | 59.301 | 42,224.139 | 1 | — | [Routes](05-pyvrp-ils-vrptw/routes.json) · [Replay](05-pyvrp-ils-vrptw/replay.json) |
| PyVRP-HGS | VRPTW | 0.049 | 59.301 | 42,797.887 | 1 | — | [Routes](06-pyvrp-hgs-vrptw/routes.json) · [Replay](06-pyvrp-hgs-vrptw/replay.json) |
| VNS/TS (C++) | EVRPTW | 0.043 | 59.307 | 42,888.685 | 1 | 0 | [Routes](07-vns-ts-evrptw/routes.json) · [Replay](07-vns-ts-evrptw/replay.json) · [Charging probe](07-vns-ts-evrptw/station_probe.json) |
| RoutingBlocks ALNS | EVRPTW | 0.171 | 59.300 | 122,405.202 | 4 | 0 | [Routes](08-routingblocks-evrptw/routes.json) · [Replay](08-routingblocks-evrptw/replay.json) · [Charging probe](08-routingblocks-evrptw/station_probe.json) |
| HMA | EVRPTW | 0.194 | 48.507 | 42,538.635 | 1 | 0 | [Routes](09-hma-evrptw/routes.json) · [Replay](09-hma-evrptw/replay.json) · [Charging probe](09-hma-evrptw/station_probe.json) |
| Gurobi MILP | CVRP | 0.309 | 58.310 | 42,382.151 | 1 | — | [Routes](10-gurobi-cvrp/routes.json) · [Replay](10-gurobi-cvrp/replay.json) |
| Gurobi MILP | VRPTW | 0.498 | 58.317 | 43,114.660 | 1 | — | [Routes](11-gurobi-vrptw/routes.json) · [Replay](11-gurobi-vrptw/replay.json) |
| Gurobi MILP | EVRPTW | 1.088 | 58.335 | 43,420.220 | 1 | 0 | [Routes](12-gurobi-evrptw/routes.json) · [Replay](12-gurobi-evrptw/replay.json) · [Charging probe](12-gurobi-evrptw/station_probe.json) |

All 11 candidates from C++ VNS/TS passed independent replay. The solver used `--granular 30 --init-time-check 0` and found its best route at 20.716 seconds. The source SHA-256 for this build was `980fa2ddc46a9e21b05766fd32e6b4de71bc43f678d951eeb570e248cae8976c`.

None of the four EVRPTW solutions visited a station. A separate probe for each solver used a real directed arc and station from this instance to verify arc energy use, time to full charge at the station's effective power and departure charge.

Gurobi terminated with `TIME_LIMIT` on all three views. The CVRP and VRPTW bounds apply to the full models. In EVRPTW the entire fleet shares two copies of each physical station. The lower bound applies to that restricted model. Replayed routes provide a feasible upper bound for the original instance.

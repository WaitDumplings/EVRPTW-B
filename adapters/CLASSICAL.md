# Classical CPU solvers

Run the commands from the repository root. Set `PY` to the Python 3.11 interpreter configured in the [README](../README.md). You also need Git and a C++17 compiler.

```bash
"$PY" adapters/prepare_classical.py
```

| Adapter and view | Runtime | Pinned version or commit |
|---|---|---|
| OR-Tools GLS, CVRP / VRPTW | `.deps/ortools/bin/python` | 9.15.6755 |
| HGS-CVRP, CVRP | `.deps/ortools/bin/python` with `.deps/hgs-build/libhgs_observed.so` | 1a927955cd2861a29d978f0d359d6e647db9319c |
| PyVRP ILS, CVRP / VRPTW | `.deps/pyvrp-ils/bin/python` | 0.14.0 |
| PyVRP HGS, VRPTW | `.deps/pyvrp-hgs/bin/python` | 0.9.0 |

All three environments use NumPy 2.4.6 and PyArrow 26.0.1. By default, the preparation script writes separate timings for environment creation, wheel downloads, offline installation, the initial HGS fetch and shared library compilation to `.deps/preparation-times.json`. The first local pip run combined download and installation in one process and the first Git fetch had no separate timer. A repeat measurement created fresh environments under `.deps/preparation-measured`, fetched the same HGS commit and compiled it. See `preparation-times.json` in that directory. The runner times independent replay separately.

| Local repeat measurements (s) | Environment creation | Wheel download | Offline installation | Git fetch and checkout | Compilation |
|---|---:|---:|---:|---:|---:|
| OR-Tools | 2.103 | 6.198 | 6.292 | — | — |
| PyVRP ILS | 2.092 | 6.806 | 4.944 | — | — |
| PyVRP HGS | 2.096 | 5.921 | 4.953 | — | — |
| HGS-CVRP | Uses the OR-Tools environment | — | — | 0.804 | 5.900 |

Set `INPUT` to the absolute path of the Parquet file. Run each of the six combinations with one thread. The runner selects the interpreter listed above. This example writes results to `repeat/`.

```bash
set -eu
: "${INPUT:?set INPUT to the input Parquet}"
for item in ortools/cvrp ortools/vrptw hgs/cvrp pyvrp-ils/cvrp pyvrp-ils/vrptw pyvrp-hgs/vrptw; do
    method=${item%/*}
    view=${item#*/}
    "$PY" bench.py run \
        --solver "$method" --view "$view" --input "$INPUT" --threads 1 \
        --seconds 60 --seed 20261103 --out "repeat/$method/$view"
done
```

All six combinations use the customer count as the fleet upper bound and set fixed vehicle costs to zero. OR-Tools and both PyVRP versions round each directed distance to the nearest millimeter. Times use milliseconds. Round travel times, service durations and window openings up, and window closings down. Capacity and demand use 1,000 integer units per cm³. Round demand up and capacity down. VRPTW enforces hard windows on service start and applies the shift to both depot departure and return. The shared replay tool computes final distance and feasibility from the original floating-point values.

HGS takes a row-major directed matrix of doubles through the authors' `solve_cvrp_dist_mtx` interface. Distance and volume use km and L. The original search uses the coordinates. The build script adds route notifications when HGS first sets or improves its global feasible incumbent and connects its loop deadline to a monotonic wall clock. OR-Tools extracts routes from Routing Solver solution events. PyVRP 0.14 uses the initial solution and incumbent callbacks in ILS. Version 0.9 observes incumbent updates in the original GA. Both versions run through their original search entry points.

Source node 0 is the depot. Customers follow Parquet order. OR-Tools maps internal indices back through its index manager. PyVRP 0.14 uses the location of each customer activity. PyVRP 0.9 and HGS retain the source customer indices. The adapter adds the start and end depots to each route and writes it to the shared event stream during search.

## VNS/TS

Use `vns-ts` for the EVRPTW view. The single-threaded C++17 implementation in this repository comes from commit `7e646c0062794a26184dfb55ac00840a49879ce8` and reproduces the VNS/TS method of Schneider, Stenger and Goeke (2014). [Published paper](https://doi.org/10.1287/trsc.2013.0490)

```bash
"$PY" adapters/prepare_electric.py --vns-only
```

The preparation script compiles `adapters/vns_ts_cpp/vns_ts.cpp` with `-std=c++17 -O2`. The default binary is `.deps/ev/vns_ts`. The compiler version, command and SHA-256 digests of the source and binary go to `.deps/ev/vns_ts-build.json`. The adapter writes explicit directed matrices and vehicle and node resources. It passes the seed, deadline and event file through `--seed`, `--deadline-monotonic` and `--events`. The first feasible solution carries the label `feasibility` and subsequent strict improvements carry `distance`. Shared replay checks distance and feasibility. The `--probe` option checks directed arc energy consumption, time to full charge and departure charge.

**Benchmark parameters.** The adapter explicitly sets `--granular 30 --init-time-check 0`. The native defaults are 0 and 1, respectively. Selection used only 9 validation instances, comparing all eight combinations of neighbor counts 0, 30, 50 and 100 with initial time checks 0 and 1. Chicago, New York and San Diego each contributed 1 instance at Cus100, Cus500 and Cus1000, giving 3 per size. All runs used seed `20261103`. The budgets were 300 seconds for Cus100 and 1,800 seconds for both larger sizes. The selected combination applies to every size without further tuning.

Iteration parameters retain the values from Table 4 of the paper. The feasibility threshold is 500, the distance phase runs for 200 VNS iterations and each perturbation allows up to 100 TS iterations. In the 500- and 1000-customer validation runs, 36 of 48 trials did not finish a full round (feasibility plus 200 distance iterations) in 1,800 seconds. Cus500 completed 12/24 trials and Cus1000 completed 0/24. For the selected combination alone, the counts were 3/3 and 0/3. The iteration parameters remained unchanged.

**Differences from the paper.** The [native implementation guide](vns_ts_cpp/README.md#changes-and-simplifications-relative-to-the-paper) explains each change and links to the code.

1. The objective is total distance with zero fixed vehicle cost. The paper minimizes fleet size first, then distance.
2. Empty routes allow the search to dispatch additional vehicles. Moves and perturbations clear routes with no customers. A saved global feasible solution can end the feasibility phase, and the search can add vehicles before iteration 500.
3. Initial construction has an optional time window check for opening routes. The selected value of 0 uses the paper's capacity and round-trip energy criteria without recharging. Customer insertions still follow window opening order.
4. Road cost, travel time and energy consumption are directed. Usable battery capacity excludes the reserve. Full recharge duration depends on each station's effective power.
5. Capacity, time window and battery violations convert to distance equivalents before applying the dynamic penalty weights from Table 4.
6. After capacity, time and energy preprocessing, keep each vertex's 30 nearest neighbors by outgoing distance and restore eligible depot and station arcs.
7. Cyclic exchanges use the available nonempty routes. A single delivery route can pair with an empty route. `stationInRe` uses only station-to-customer arcs to insert or remove a station immediately before the customer.
8. Tabu attributes consist of a directed arc and a route. Different charging segments on the same route share these attributes.
9. Diversification tracks vertex and route pairs. It penalizes new attributes on affected routes and normalizes frequencies by the number of TS moves made in the current round.
10. Each candidate move recomputes resources and distance node by node on the affected routes. A TS block may end early when no move is admissible or the wall-clock deadline arrives.
11. A single wall-clock budget covers the method. After each full round, the solver rebuilds an initial solution and retains the global best. Reported routes must arrive before the deadline and pass shared replay.

**Fidelity.** Each of the 92 public Schneider instances ran for one full round with native defaults (`--granular 0 --init-time-check 1`). The reference is the authors' best of ten runs in Tables 5 and 6. For the 31 instances with equal vehicle counts, the mean distance gap was **+0.098%**. Of these, 27 matched at the paper's two-decimal precision and 4 were longer. This implementation minimizes distance alone and used more vehicles on the other 61 instances. Their vehicle counts and distances are reported separately. All 5,247 native candidates passed shared replay. [Instance-level fidelity results](../docs/FIDELITY.md)

## LKH-3

| Method and view | Source and implementation | Executable | Vehicle upper bound `k` passed to LKH |
|---|---|---|---|
| `lkh/cvrp` | Keld Helsgaun's original LKH-3.0.10, problem type `ACVRP` | `.deps/lkh-3.0.10/bin/LKH` | Capacity packing count `b` plus 2 |
| `lkh/vrptw` | **Grade B** adaptation of the same release with separate directed travel times, problem type `CVRPTW` | `.deps/lkh-3.0.10/bin/LKH-vrptw-time` | Feasible construction count `g` plus `max(2, ceil(g/4))` |

The author retains rights to the code and licenses LKH-3 for academic and noncommercial use only. The preparation script verifies the original archive's SHA-256 digest `c7432409e359f4b712983be8670b351b20875de1be93d7b1a074c45e1744f910`, builds both versions and records build times and checksums. The patch SHA-256 is `0472cec9a8036f9b17e3d93a43025150c99732839e88397b09ed2eae3ff902a4`. Building requires a C compiler, GNU make and patch. Running requires Linux, GNU time (`/usr/bin/time`) and `timeout` from GNU coreutils. [Archived release page](https://web.archive.org/web/20240630232626id_/http://webhotel4.ruc.dk/~keld/research/LKH-3/) · [Original archive](http://akira.ruc.dk/~keld/research/LKH-3/LKH-3.0.10.tgz) · [Time matrix patch](patches/lkh-3.0.10-vrptw-time.patch)

```bash
"$PY" adapters/prepare_lkh.py
"$PY" bench.py run --solver lkh --view cvrp  --input "$INPUT" --threads 1 --seconds 60 --seed 20261103 --out repeat/lkh
"$PY" bench.py run --solver lkh --view vrptw --input "$INPUT" --threads 1 --seconds 60 --seed 20261103 --out repeat/lkh
```

Both views minimize directed distance and round input distances to the nearest integer decimeter. Load uses 1 integer unit per cubic centimeter. Round each customer's demand up and vehicle capacity down. Both rounded values must fit in LKH's signed 32-bit integers. The adapter streams trial and run candidates during search. Independent replay on the original floating-point data determines final distance, vehicle count and feasibility.

For CVRP, process integer demands in descending order and assign each to the first vehicle with enough remaining capacity. This gives packing count `b`. For VRPTW, construct routes that respect capacity, customer windows, service times and depot shifts to obtain count `g`. Sort customers by latest time, earliest time and node ID. Choose the feasible insertion with the smallest increase in directed distance, breaking ties by route creation order and insertion position. Open a route only if no existing route can take the customer. Check insertions with LKH's integer times and loads, then replay the full construction with the original floating-point data. Construction sets only `VEHICLES`. LKH builds its own initial solution. Both views allow empty routes. The wall-clock budget includes fleet construction, input generation, subprocess startup and route extraction.

In `result.json`, `adapter.vehicle_bound_basis` and `adapter.vehicle_bound_basis_vehicles` record the construction method and vehicle count. `adapter.vehicle_bound_construction_s` records the time spent on construction and `adapter.vehicle_upper_bound` gives the limit passed to LKH. The top-level `vehicles` field gives the fleet size of the best feasible solution selected by independent replay. `vehicle_bound_reached` indicates whether that solution uses the full allowance. This field is `null` if the run finds no feasible solution within budget.

Formal runs disable system call tracing and sampling profilers. GNU time reports `native_user_cpu_s`, `native_system_cpu_s` and `native_peak_rss_kib` when the subprocess exits, covering LKH and its `timeout` wrapper. All three fields appear in the `adapter` object in `result.json`. The native LKH log reports process user CPU time as `Time`.

`TRAVEL_TIME_SECTION` lists the directed integer travel times row by row at the original dimension, including the depot. The adapter defaults to milliseconds and rounds travel time, service duration and window openings up and window closings down. Depot shifts use the same rules. It records time scale and cost precision separately. Window preprocessing uses actual travel times to detect arcs that must arrive late and follows upstream handling of pruned arcs. Their search cost is `M` and effective time is `max(M, original travel time)`. The sentinel `M` marks pruned arcs. Shared replay reads the physical travel times. Search compares penalties first, then total distance.

Lines 673–679 of upstream LKH-3.0.10 `SRC/ReadProblem.c` assign the same nonzero `DepotId` to depot copies in both halves of the asymmetric transformation. The penalty function maps these copies back to the original depot for each physical directed arc. Before each time matrix lookup, the patch verifies that both row and column indices lie in `1..Dim`. On failure, `eprintf` reports the mapped indices, original dimension and both endpoints' `Id` and `DepotId` values, then terminates the solver.

The LKH parameter file specifies `PROBLEM_FILE`, `RUNS=1000000`, `SEED`, `MTSP_MIN_SIZE=0`, `TOTAL_TIME_LIMIT`, `OUTPUT_TOUR_FILE=trial-$.tour` and `TOUR_FILE=run-$.tour`. The problem file specifies `VEHICLES`. Maximum trials, move types, candidate sets and edge cost `PRECISION` retain upstream defaults. `TOTAL_TIME_LIMIT` comes from `ctx.remaining()`. The parent process enforces the wall-clock deadline for the whole task.

- LKH-3 always queries process user CPU time inside the active-node loop of each search. In the CVRP measurements, system CPU time accounted for about 22%–34% of wall time. Omitting `TOTAL_TIME_LIMIT` left these queries and their overhead in place, so the benchmark retains the parameter.
- The formal configuration uses `RUNS` and `MAX_TRIALS` without validation-set tuning. `RUNS=1000000` allows search to continue until the external deadline. `MAX_TRIALS` uses the upstream default, the transformed internal node count `Dimension`.

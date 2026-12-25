# VNS/TS in C++

This single-threaded C++17 implementation reproduces Schneider, Stenger and Goeke (2014), *The Electric Vehicle-Routing Problem with Time Windows and Recharging Stations*, Transportation Science 48(4). It reads the explicit matrix file written by the EV adapter's `_native_input`. Each improving feasible solution produces one JSON line with `routes`, `internal_objective`, `stage`, `elapsed_s` and `iteration`. In the benchmark, use method `vns-ts` and view `evrptw`. [Published paper](https://doi.org/10.1287/trsc.2013.0490) · [Build and evaluation guide](../CLASSICAL.md#vnsts)

To compile and run the standalone solver from this directory, use the following commands.

```bash
g++ -std=c++17 -O2 -o vns_ts vns_ts.cpp
./vns_ts INPUT --events events.jsonl --seed 20261103 --granular 30 --init-time-check 0 --budget 60
./vns_ts INPUT --events events.jsonl --seed 20261103 --granular 30 --init-time-check 0 --deadline-monotonic <CLOCK_MONOTONIC_seconds>
./vns_ts INPUT --probe <station_id>     # Arc energy (kWh), charging time (s), usable energy at departure (kWh)
```

## Command-line options and compile-time constants

| Search option | Native default | Purpose |
|---|---:|---|
| `--eta-feas` | 500 | VNS iteration threshold for the feasibility phase |
| `--eta-dist` | 200 | VNS iterations in the distance phase of each round |
| `--eta-tabu` | 100 | Maximum TS iterations after each perturbation |
| `--granular` | 0 | Neighbors retained per vertex. Use 0 for all candidate arcs that survive preprocessing. |
| `--init-time-check` | 1 | Open a route when a trial insertion incurs a time penalty during construction. Set 1 to enable or 0 to disable. |

The remaining parameters from Table 4 are compile-time constants. Recompile after changing them.

| Parameter | Compile-time value |
|---|---|
| Relative difference for simulated annealing Δ_SA | 0.08 |
| Initial penalty weights for capacity, time windows and energy α₀, β₀, γ₀ | 10 each |
| Minimum and maximum penalty weights | 0.5, 5000 |
| Penalty adjustment factor δ and consecutive iteration threshold η_penalty | 1.2, 2 |
| Random tabu tenure | 15 to 30 iterations, inclusive |
| Diversification weight λ_div | 1.0 |

Use `--seed` (native default 1) and either `--budget` (default 60 seconds) or `--deadline-monotonic` (absolute deadline). The first positional argument names the input file. Use `--events` for the JSONL file of improving routes and `--probe` for the station ID to check. [Parameter definitions and argument parsing](vns_ts.cpp)

## Benchmark parameters

For every instance size the adapter sets two nondefault options, `--granular 30 --init-time-check 0`. Selection used only 9 validation instances. Chicago, New York and San Diego contributed 3 instances per size across Cus100, Cus500 and Cus1000, one per city and size. All runs used seed `20261103`. The comparison covered all eight combinations of `granular` values 0, 30, 50 and 100 with `init-time-check` values 0 and 1. No further tuning took place.

The iteration limits from Table 4 remain η_feas = 500, η_dist = 200 and η_tabu = 100. A full round includes the feasibility phase followed by 200 distance-phase VNS iterations. Validation allowed 300 seconds for Cus100 and 1,800 seconds for Cus500 and Cus1000. Across the two larger sizes, 36 of 48 trials did not complete a full round. Cus500 completed 12/24 and Cus1000 completed 0/24. With the selected parameters alone the counts were 3/3 and 0/3. The wall-clock budget did not change the iteration limits.

## Changes and simplifications relative to the paper

Search follows Figure 1 in the paper. Each VNS perturbation leads to a tabu search (TS), followed by a simulated annealing acceptance decision. The implementation retains the 15 cyclic exchange neighborhoods in Table 2, 2-opt*, relocation, customer exchange, station insertion and removal, and penalties for time warp, overload and energy shortfalls. The following details describe the C++ solver and its EVRPTW-B adapter. [Section 4 and Table 4](https://doi.org/10.1287/trsc.2013.0490) · [C++ source](vns_ts.cpp)

1. **Objective.** The paper prioritizes vehicle count, then distance. EVRPTW-B sets fixed vehicle costs to zero and ranks feasible solutions by total directed distance. TS compares moves by generalized cost.
2. **Vehicle dispatch and empty routes.** The paper starts with a fixed fleet and adds vehicles after reaching the feasibility threshold without a solution. This implementation always keeps at least one empty route available. After moves and perturbations it clears affected routes with no customers and recomputes costs and indices. Output contains only delivery routes. At the end of a VNS block, either a feasible accepted solution or a saved global feasible solution can start the distance phase.
3. **Initial construction.** Sort customers by polar angle around the depot and insert them by incremental distance at positions consistent with window opening order. The native setting of 1 also opens a route if an insertion incurs a time penalty. The benchmark setting of 0 uses only load and round-trip energy without recharging to decide when to open a route. This option affects construction alone. Both search and replay enforce time windows.
4. **Roads and batteries.** The adapter supplies double-precision directed matrices for distance, travel time and energy. Usable energy equals full capacity less the reserve. Vehicles recharge linearly to full at each station's effective power. The 2-opt* move exchanges route tails while preserving direction. The published instances derive arc resources from planar coordinates and uniform travel, consumption and charging coefficients.
5. **Penalty units.** Divide total distance across the matrix by total travel time or total energy consumption to convert the corresponding violation into equivalent distance. One full vehicle capacity of overload corresponds to 0.2 times the initial total route distance. Apply the dynamic penalty weights from Table 4 to these converted values.
6. **Preprocessing and candidate arcs.** Screen customer pairs for capacity and energy feasibility between charging opportunities. Use directed travel times to check late arrivals and depot return deadlines. Prune arcs only when a resource or deadline would be exceeded. The benchmark keeps the nearest 30 destinations by outgoing distance among the surviving arcs, then restores all other eligible depot and station arcs. Lists can therefore exceed 30 entries.
7. **Perturbations and station moves.** The cyclic exchanges in Table 2 target 2–4 routes with maximum chain lengths of 1–5. When fewer routes exist, the exchange uses the available routes. A single delivery route pairs with an empty route. The original `stationInRe` uses arcs leaving stations. Here the arc must end at a customer, and the move can insert or remove a station only immediately before that customer.
8. **Tabu attributes.** The paper identifies a segment by arc, route and the preceding and following station or depot. This implementation records only the directed arc and route. For an arc absent from the current solution, check its tabu status on the target route. Random tenure remains 15–30 iterations. A new global best feasible distance can override tabu status.
9. **Diversification.** Track frequencies by vertex and route, omitting the surrounding charging segment. When a move fails to improve the current penalized cost and does not qualify for aspiration, sum the frequencies of new customer assignments and station occurrences on affected routes. Normalize by the number of TS moves executed this round. The scale factor is the square root of the product of the current fleet size and the total number of physical customers and stations. TS uses diversification to select moves. Perturbations register tabu tenure only for removed arcs. Executed TS moves update frequencies.
10. **Move evaluation.** Recompute the one or two routes affected by each candidate move and reuse cached results for the others. Evaluation time depends on the lengths of those routes. The paper uses constant-time incremental evaluation. Each TS block allows at most η_tabu iterations and can stop early when no move is admissible or the wall-clock deadline arrives.
11. **Time limits, restarts and output.** The paper reports the best of ten runs. EVRPTW-B includes input writing, native process startup and search in a single wall-clock budget. After each complete round it rebuilds the initial solution and retains the global best across rounds. Each round derives its initial temperature from the starting solution, cools linearly during the distance phase and uses `1e-5` for the last 20% of iterations. The first feasible event carries `feasibility` and later strict improvements carry `distance`. Shared replay checks each candidate against the original directed matrices. [Adapter](../non_learning/electric.py) · [Shared replay](../../replay.py)

## Validation

An independently written checker verified each solution from the synthetic instances. Checks covered exactly one visit per customer, capacity, hard windows and waiting, arrival charge on each arc, time to full charge at stations, depot return time and total distance.

| Instance | Budget | First feasible solution | Result |
|---|---|---|---|
| 30 customers, 5 stations | 20 s | 0.00 s | All 33 solutions passed |
| 100 customers, 10 stations, binding battery and time windows | 20 s | 0.01 s | All 149 solutions passed. The final solution used 7 routes and 5 charges. |
| 100 customers, 10 stations, loose constraints | 20 s | 0.01 s | All 47 solutions passed |
| 500 customers, 30 stations, all arcs | 30 s | 0.19 s | 97 solutions passed in 165 tabu iterations |
| 500 customers, 30 stations, `--granular 30` | 30 s | 0.23 s | 399 solutions passed in 1,810 tabu iterations with a shorter distance |

Each of the 92 public Schneider instances completed one full round with native defaults (`--granular 0 --init-time-check 1`) and seed `20261103`. All 5,247 native candidates passed shared replay. Compared with the best of ten standard VNS/TS runs in Tables 5 and 6, the mean distance gap on the 31 instances with equal vehicle counts was **+0.098%**. Of these, 27 matched to the paper's two decimal places and 4 were longer. This implementation minimizes distance alone and used more vehicles on the remaining 61 instances, which are reported separately. With the benchmark settings, all 11 candidates from the 60-second Chicago Cus100 example passed replay. The best route covered 42,888.685 meters with 1 vehicle and 0 station visits. [Instance-level fidelity results](../../docs/FIDELITY.md) · [Chicago run records](../../examples/chicago-cus100/README.md)

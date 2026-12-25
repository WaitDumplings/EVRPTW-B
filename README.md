# EVRPTW-B

EVRPTW-B compares solvers for CVRP, VRPTW and EVRPTW on the same [EVRPTW-D](https://github.com/WaitDumplings/EVRPTW-D-HF) instances. It independently checks each route against the original directed road matrices. The registry contains nine classical solver configurations. The [Chicago Cus100 example](examples/chicago-cus100/README.md) records 60-second runs for 12 combinations of solver and problem, including C++ VNS/TS. The [results CSV](examples/chicago-cus100/summary.csv) retains full precision.

| Problem | Classical solvers |
|---|---|
| CVRP | OR-Tools GLS, HGS-CVRP, PyVRP-ILS, Gurobi, LKH-3 |
| VRPTW | OR-Tools GLS, PyVRP-ILS, PyVRP-HGS, Gurobi, LKH-3 with a separate travel time matrix |
| EVRPTW | VNS/TS, RoutingBlocks ALNS, HMA, Gurobi |

The [learning baselines](learning/README.md) include POMO, RouteFinder, RRNCO and other neural solvers. The guide lists upstream sources, commands and single-instance checks for training and inference.

## Repository guide

- [Solver implementations](adapters/non_learning/) cover classical routing methods, EV heuristics and Gurobi models. [adapters/](adapters/) also contains environment setup, native builds and charging probes.
- [bench.py](bench.py) runs one or more instances. [runtime.py](runtime.py) registers solvers and problem variants. [worker.py](worker.py) manages solver processes and exports candidate routes.
- [replay.py](replay.py) checks routes against the original matrices. [summarize.py](summarize.py) builds the acceptance table from local runs.
- The [CPU solver integration guide](EVRPTW-B_CPU_SOLVER_HANDOFF.md) lists upstream sources, supported variants and acceptance criteria.

## Set up the environment

Run the commands from the EVRPTW-B repository root. If you already have the pinned reader and its environment, point to them directly.

```bash
export EVRPTWD_READER="$(realpath ../EVRPTW-D-HF-city-v2)"
PY="$EVRPTWD_READER/.venv/bin/python"
```

On a fresh Linux checkout, the following commands create a Python 3.11 controller environment and fetch the pinned reader. Building native solvers also requires Git and a C++17 compiler.

```bash
python3.11 -m venv .venv
PY="$PWD/.venv/bin/python"
"$PY" -m pip install numpy==2.4.6 pyarrow==26.0.1
mkdir -p .deps
git clone https://github.com/WaitDumplings/EVRPTW-D-HF.git .deps/reader
git -C .deps/reader checkout --detach e2cf4825dd6a7c4ecd2cf88bef6cb206908ae50e
```

A fresh checkout defaults to `.deps/reader`. To reuse an existing EVRPTW-D reader, set `EVRPTWD_READER` to its absolute path. The six classical configurations can be installed separately using public dependencies.

```bash
"$PY" adapters/prepare_classical.py
```

For VNS/TS alone, compile the included single-threaded C++17 implementation.

```bash
"$PY" adapters/prepare_electric.py --vns-only
```

For the full set of EV heuristics and Gurobi, use a Git account with access to the required source repositories.

```bash
"$PY" adapters/prepare_electric.py
```

To share built environments and native libraries across checkouts, set the same `EVB_DEPS=/absolute/path/to/deps` before running the setup scripts or solvers.

OR-Tools, PyVRP-ILS and PyVRP-HGS use separate environments. VNS/TS uses the C++ implementation in this repository. RoutingBlocks and HMA use road network commit `bd94474c551b39ac90e98a25a2cc43cb919f81b8`. See [solver versions and numeric conversions](adapters/CLASSICAL.md).

The setup script fetches the group's Gurobi models and shared resources over SSH by default. It fetches the road network adaptations of RoutingBlocks and HMA over HTTPS. Use `EVB_GROUP_REPO_URL` and `EVB_ROAD_REPO_URL` respectively to select mirrors. The script checks out the pinned commits.

The Gurobi acceptance run used `gurobipy==13.0.2` with a valid license in the local `maojie` environment. On another machine, point `EVB_PYTHON_GUROBI` to an interpreter with Gurobi, NumPy, PyArrow and a license for the required problem size. See [runtime.py](runtime.py) for other interpreter settings.

See the [CPU solver integration guide](EVRPTW-B_CPU_SOLVER_HANDOFF.md) for the original repositories. The [third-party notices for the road network adaptations](https://github.com/WaitDumplings/Benchmark/blob/bd94474c551b39ac90e98a25a2cc43cb919f81b8/THIRD_PARTY_NOTICES.md) document the upstream sources, pinned commits and licenses for RoutingBlocks and HMA.

LKH-3 has a separate setup script. CVRP runs the original 3.0.10 release. VRPTW runs a patched version that accepts an independent travel time matrix. See [build instructions, licensing and provenance](adapters/CLASSICAL.md#lkh-3).

## Reference input

Acceptance testing uses the verified first Chicago `train/Cus100` slot from the EVRPTW-D Stage 2 delivery. Set `DATA_ROOT` to the delivery directory or point `INPUT` to a copy of the same Parquet file. The runner checks both the instance ID and the SHA-256 digest.

```bash
ID=626c1a86d16d7c06ab213f62
SHA=7b9061e7ff08e1de2567c24a6b41d10a28ea6adb2c582418b09fd3ceb4aa4b91
DATA_ROOT="${DATA_ROOT:-../city-v2-output}"
INPUT="${INPUT:-$DATA_ROOT/instances/chicago/train/Cus100/$ID.parquet}"
args=(--input "$INPUT" --expect-id "$ID" --expect-sha256 "$SHA" --threads 1 --seed 20261103 --out acceptance)
```

## Reproduce the single-instance runs

The commands run all 12 combinations in the order specified in the integration guide. Each uses the default 60-second budget for `bench.py run`. Repeating a command creates a new `attempt-NNN` and preserves earlier attempts. Each command completes replay before exiting.

```bash
"$PY" bench.py run --solver ortools       --view cvrp   "${args[@]}"
"$PY" bench.py run --solver ortools       --view vrptw  "${args[@]}"
"$PY" bench.py run --solver hgs           --view cvrp   "${args[@]}"
"$PY" bench.py run --solver pyvrp-ils     --view cvrp   "${args[@]}"
"$PY" bench.py run --solver pyvrp-ils     --view vrptw  "${args[@]}"
"$PY" bench.py run --solver pyvrp-hgs     --view vrptw  "${args[@]}"
"$PY" bench.py run --solver vns-ts        --view evrptw "${args[@]}"
"$PY" bench.py run --solver routingblocks --view evrptw "${args[@]}"
"$PY" bench.py run --solver hma           --view evrptw "${args[@]}"
"$PY" bench.py run --solver gurobi        --view cvrp   "${args[@]}"
"$PY" bench.py run --solver gurobi        --view vrptw  "${args[@]}"
"$PY" bench.py run --solver gurobi        --view evrptw "${args[@]}"
"$PY" summarize.py "acceptance/$ID"
```

## Timing and route validation

Each solver uses one CPU core and one solver thread. After the shared reader loads the instance and the worker imports the adapter, the controller starts the heuristic budget on a monotonic wall clock. This budget includes matrix conversion, initial solution construction and search, starting when the adapter receives the instance. Gurobi builds the model and calls `model.update()` to register variables and constraints first. It records this time separately as `model_build_s` in `result.json`. Its solve budget includes building and installing the MIP start and running optimization. The controller preserves each solver's shutdown margin and terminates any solver process group still running at the deadline. Earlier Chicago examples follow the timing protocol in effect when they ran.

Each candidate in `events.jsonl` contains complete node sequences and the time of submission to the evaluator. After search, independent replay uses the original nodes, directed distances and corresponding travel times to check customer coverage, capacity, time windows and depot return times. It also checks battery levels and full recharging at each station for EVs. Tolerances are `1e-8` for time and battery comparisons and `1e-6 cm³` for load. Replay and charging probes have separate timers.

From a single event stream, `checkpoints.json` reconstructs the state at **60, 300, 600, 900, 1200, 1500 and 1800 seconds**. Each checkpoint records the shortest complete solution submitted by that time that passes replay, including its routes and distance in meters. Before the first feasible solution, `best` is `null`. If a solver finishes early, its last known state carries forward. Shorter runs record only the standard checkpoints within budget and the budget endpoint. Archiving and replay take place after timed search, so search never pauses or restarts for a checkpoint.

Gurobi checkpoints also store the latest optimizer lower bound (`lower_bound_m`) and upper bound (`upper_bound_m`). Each remains `null` until reported. Both are independent of replay distance. The EV model allows two copies of each physical station across the entire fleet, so the bounds apply to that restricted formulation. `routes.json` stores the best feasible routes within budget. `replay.json` gives the replay trace for each vehicle and arc. `result.json` records the input identity, CPU, versions, solver wall time, time to the first feasible solution and final status.

To repeat replay using only the input and exported routes, run the following command. It verifies the input digest and instance ID before printing each vehicle's arc-by-arc trace.

```bash
"$PY" replay.py --input "$INPUT" --routes "examples/chicago-cus100/01-ortools-cvrp/routes.json" --trace
```

## Formal Test1 evaluation

Chicago and Houston contribute 300 Test1 instances. The following commands schedule OR-Tools, HGS-CVRP, PyVRP-ILS, Gurobi and LKH in registry order for 1,500 CVRP runs. Each task runs once for 30 minutes and records the best feasible solution at 1, 5, 10, 15, 20, 25 and 30 minutes.

```bash
"$PY" scripts/run_test1.py --data-root ../city-v2-output --out ../test1-cvrp --view cvrp --plan-only
"$PY" scripts/run_test1.py --data-root ../city-v2-output --out ../test1-cvrp --view cvrp
```

For each solver, the runner first processes Cus100 and Cus500 in parallel across both cities, then runs Cus1000. To resume after an interruption, repeat the command with the same results directory. See the [Test1 guide](docs/formal-test1.md) for concurrency, solver selection, checkpoints and failures.

# Formal Test1 evaluation for Chicago and Houston

Select `--view cvrp --solver all` to evaluate five solvers on the same 300 Test1 instances, for 1,500 solver and instance combinations. Each task uses one solver thread and the same random seed. Formal evaluation disables system call tracing, sampling profilers and extra diagnostic probes. Collect additional diagnostics in separate runs. All three views can read the same Stage 2 Parquet file. [Environment setup and dependencies](../README.md#set-up-the-environment)

| City | Cus100 | Cus500 | Cus1000 | Total |
|---|---:|---:|---:|---:|
| Chicago | 50 | 50 | 50 | 150 |
| Houston | 50 | 50 | 50 | 150 |
| Total | 100 | 100 | 100 | 300 |

## Preview and run the plan

Run the commands from the EVRPTW-B root. Point `PY` to the controller environment's interpreter. Set `DATA_ROOT` to the Stage 2 delivery root containing `instances/` and `reports/`. The three size directories for each city sit under `instances/chicago/test1/` and `instances/houston/test1/`. Choose a writable results directory for this configuration.

```bash
DATA_ROOT=../city-v2-output
OUT=formal/cvrp-test1
args=(--data-root "$DATA_ROOT" --out "$OUT" --view cvrp --solver all
      --cities chicago houston --small-jobs 32 --large-jobs 20
      --seconds 1800 --seed 20261103)

"$PY" scripts/run_test1.py "${args[@]}" --plan-only
"$PY" scripts/run_test1.py "${args[@]}"
```

Use `--plan-only` to verify the inputs and schedule before launching solvers. The commands above use the default cities, methods, concurrency limits, budgets and seed. CVRP runs `ortools`, `hgs`, `pyvrp-ils`, `gurobi` and `lkh` in order. Each method processes two batches.

| Batch per method | Inputs | Instances | Default concurrency limit |
|---|---|---:|---:|
| First | Cus100 and Cus500 combined across both cities | 200 | 32 |
| Second | Cus1000 from both cities | 100 | 20 |

Parallelism is across instances. The second batch starts only after the first finishes. The next method starts after both batches finish. Lower `--small-jobs` and `--large-jobs` to fit the available physical cores and memory. Each process needs memory for its own models and matrices on large instances.

## Checkpoints and results

Each task starts a single 1,800-second solve. The runner uses event timestamps from that search to extract results at 60, 300, 600, 900, 1,200, 1,500 and 1,800 seconds and saves them to `checkpoints.json`. Each checkpoint selects the shortest solution in meters among routes submitted by that time that pass independent replay. Until the first feasible solution, `best` is `null`. If search ends early, later checkpoints retain the best result so far. For a custom budget, the runner keeps the standard checkpoints within budget and adds the budget endpoint.

Heuristic timing starts when the adapter receives the instance and includes initial construction and improvement search. Gurobi starts its solve timer after model construction and records the build time separately as `model_build_s`. After the solve, the runner reads events timestamped with a monotonic clock, replays them independently and writes the archives. Gurobi checkpoints also record the latest model bounds. Unavailable bounds remain `null`.

Each attempt's `result.json` records the input ID, SHA-256 digest, seed, budget and final status. For feasible solutions, `routes.json` holds the best routes within budget and `replay.json` holds their arc-by-arc replay. The attempt record preserves timeouts without feasible solutions, execution errors, license issues and replay failures. Count successes using `status=pass`. Inspect `status` and `reason` in `result.json` to diagnose failures. [Timing and route validation](../README.md#timing-and-route-validation)

During or after a run, summarize status counts by method, view, city and size or export individual checkpoint records.

```bash
"$PY" scripts/report_test1.py --out "$OUT"
"$PY" scripts/report_test1.py --out "$OUT" --csv "$OUT/checkpoints.csv"
```

The CSV contains one row per actual checkpoint, including instance ID, method, checkpoint time in seconds and total feasible distance in meters. For pending or failed tasks with no checkpoints, the CSV retains the status and leaves checkpoint fields blank. Use the status summary to count tasks. All seven checkpoints belong to one solve.

## Resume, add solvers and retry

The first formal run fixes the cities, Test1 input list, file digests (SHA-256), view, budget per instance and random seed in `$OUT/manifest.json`. After an interruption, repeat the original command with the same `--out`. The scheduler validates the manifest and existing results and completes unfinished tasks. Only one scheduler may use a results directory at a time. Reports can still read attempts from the earlier four-checkpoint protocol. A resumed run records the current protocol in a new attempt.

If the first run covered only some methods, wait for the scheduler to finish, then use the same `--out` with another method or `--solver all`. The scheduler skips complete results. This example adds Gurobi alone with the same two cities, default budget and seed. Use a new results directory if the cities, inputs, view, budget or seed change.

```bash
"$PY" scripts/run_test1.py --data-root "$DATA_ROOT" --out "$OUT" --view cvrp --solver gurobi
```

After resolving license, environment or execution issues, append `--retry-errors` to the original command to retry each technical failure once. Each retry writes to a new attempt directory and preserves previous failures. A run with no feasible solution within budget (`no_feasible_within_budget`) is a completed measurement. Both resume and technical retries skip it.

```bash
"$PY" scripts/run_test1.py "${args[@]}" --retry-errors
```

## Select cities, solvers and views

Use `--cities chicago` or `--cities houston` to evaluate one city with 150 instances. The `--solver` option accepts `all` or one method name. The `all` setting runs all registered methods for the selected view in sequence.

| `--view` | Available `--solver` values |
|---|---|
| `cvrp` | `ortools`, `hgs`, `pyvrp-ils`, `gurobi`, `lkh` |
| `vrptw` | `ortools`, `pyvrp-ils`, `pyvrp-hgs`, `gurobi`, `lkh` |
| `evrptw` | `vns-ts`, `routingblocks`, `hma`, `gurobi` |

These commands preview the plans for one CVRP solver, PyVRP-HGS on VRPTW and RoutingBlocks on EVRPTW. To run an evaluation, install the corresponding dependencies, arrange any required license and remove `--plan-only`.

```bash
"$PY" scripts/run_test1.py --data-root "$DATA_ROOT" --out formal/cvrp-test1-chicago --cities chicago --view cvrp --solver hgs --plan-only
"$PY" scripts/run_test1.py --data-root "$DATA_ROOT" --out formal/vrptw-test1 --view vrptw --solver pyvrp-hgs --plan-only
"$PY" scripts/run_test1.py --data-root "$DATA_ROOT" --out formal/evrptw-test1 --view evrptw --solver routingblocks --plan-only
```

To diagnose a specific Parquet file, pass it directly to `bench.py run` or `bench.py batch`. The full two-city Test1 schedule and resume logic live in `scripts/run_test1.py`. [Single-instance examples](../README.md#reproduce-the-single-instance-runs)

### Add a method outside the registry

Append the method name, module and views to `SOLVERS` in `runtime.py` to preserve existing result directory numbers. Implement `solve(method, task, ctx)` in the adapter. Search within the budget given by `ctx.remaining()` and emit complete routes immediately with `ctx.emit(routes)`. Use the original `node_idx` values, with each vehicle starting and ending at 0. EVRPTW adapters must also implement `charge_probe` on the same instance. Then run `--solver <method_name>` with the same Test1 manifest, seed, deadline and replay tool. To select a separate environment, set `EVB_PYTHON_<METHOD_NAME>` with the method name in uppercase and hyphens replaced by underscores.

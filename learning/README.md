# Learning baselines

All three views read the same EVRPTW-D Parquet file. Each model can use a separate environment. The repository's top-level `replay.py` validates routes independently. Fine-tuning tests use training instances. A single backward pass checks the training pipeline. The example routes support debugging.

## Upstream source code

Run the commands from the repository root. Public model dependencies are pinned to upstream commits. Access to EVRPTW_DB_ICLR requires team GitHub permissions. Download weights from each model's release source. To fetch a subset, append names such as `--only POMO EVRPTW-D-HF`.

```bash
python learning/fetch_sources.py --dest .deps/learning
export EVRPTWD_READER="$PWD/.deps/learning/EVRPTW-D-HF"
```

## POMO CVRP

Use the authors' CVRP100 checkpoint. Project longitude and latitude onto a local plane with one scale for both axes and divide demand by vehicle capacity. Try each customer as the first stop and select feasible routes by their original directed road distance. The training check samples from the same weights, uses the mean road cost within each group as the REINFORCE baseline, scales advantages by the same length scale used for projected coordinates and performs one Adam update. The output routes come from the rollout before that update.

```bash
python learning/pomo_cvrp_smoke.py "$INSTANCE" --reader "$EVRPTWD_READER" --pomo .deps/learning/POMO --out outputs/pomo.json
python learning/pomo_cvrp_smoke.py "$INSTANCE" --reader "$EVRPTWD_READER" --pomo .deps/learning/POMO --train-step --out outputs/pomo-step.json
python replay.py --input "$INSTANCE" --routes outputs/pomo.json
```

See [examples/learning-chicago](../examples/learning-chicago) for local Chicago run records. Keep each record with its paper configuration, source revision and training checkpoint identity.

## Other models

| Method and problem | Integration guide |
|---|---|
| RouteFinder RF-TE on CVRP and VRPTW | [Upstream model and time scaling](rf/README.md) |
| RRNCO and RRNCO+RADAR on CVRP and VRPTW, MatNet+RADAR on CVRP | [Directed road models](road/README.md) |
| Lin EVRPTW-RL, Chen DRL-TS and TERRAN on EVRPTW | [Team implementations, weights and training checks](ev/README.md) |

The EV integration includes a battery reserve boundary test. It checks arrival with exactly 10 kWh remaining and with 0.001 kWh less, then compares charging times for the same energy at 10 kW and 40 kW stations. Run the following command to verify these cases.

```bash
PYTHONPATH="$PWD:$PWD/.deps/learning/EVRPTW_DB_ICLR:$PWD/.deps/learning/EVRPTW_DB_ICLR/EVRPTW_Core" python -m pytest -q learning/ev/test_reserve.py
```

## Verify on a server

Point `INSTANCE` to Chicago train/Cus100 file `7e21cd8cd93f6dfcd657ca02.parquet` (SHA-256 `93b3344800a6c6ed37cdf736e18cff3b693efbb52f94a31ef480e77ce63f5f40`). Run the following command in an environment with `EVRPTWD_READER` set.

```bash
python learning/verify_examples.py "$INSTANCE"
```

This command reads each submitted route and recomputes distance, feasibility and customer coverage on the original float64 road matrices. Verification requires only the data reader, NumPy and PyArrow. RF-TE and RRNCO have different upstream dependencies. The local runs used separate Python 3.11 environments with rl4co 0.7.0 and 0.6.0, respectively.

## Papers and implementation credits

| Configuration | Paper and upstream source |
|---|---|
| POMO | [POMO](https://arxiv.org/abs/2010.16011) · [Authors' repository](https://github.com/yd-kwon/POMO) |
| RF-TE | [RouteFinder](https://arxiv.org/abs/2406.15007) · [Authors' repository](https://github.com/ai4co/routefinder) |
| RRNCO | [RRNCO](https://proceedings.iclr.cc/paper_files/paper/2026/file/9446c291a8744a125a0bda5b18f4d5a1-Paper-Conference.pdf) · [Authors' repository](https://github.com/ai4co/real-routing-nco) |
| RRNCO+RADAR, MatNet+RADAR | [RADAR](https://proceedings.iclr.cc/paper_files/paper/2026/file/d28077e5ff52034cd35b4aa15320caea-Paper-Conference.pdf) · [Authors' repository](https://github.com/yihang0410/RADAR) |
| Lin EVRPTW-RL | [Paper](https://arxiv.org/abs/2010.02068) · The team implementation uses the paper's sum aggregation. |
| Chen DRL-TS | [Paper](https://doi.org/10.1007/978-3-031-14714-2_25) · The team implementation uses the hard-constraint phase with energy consumption on edges. |
| TERRAN | [Paper](https://intra.engr.ucr.edu/~nyu/papers/2025-TERRAN.pdf) · [Authors' repository](https://github.com/NanpengYu/TERRAN) · These runs use the team's updated EVRPTW_DB_ICLR implementation. |

Local Chicago Cus100 checks covered 11 model and view combinations across 8 model configurations. All five CVRP and three VRPTW combinations loaded published weights with strict parameter matching and produced separate inference and single-step training records. The three EVRPTW combinations used random initialization for gradient checks and post-update decoding. All 19 records passed independent replay on the original instance. Each solution covered all 100 customers. These results document integration checks.

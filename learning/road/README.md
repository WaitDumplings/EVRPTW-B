# Single-instance checks for RRNCO and RADAR

Run from the benchmark root using the project's Parquet reader and `replay.py`. All methods return per-vehicle routes in original node indices and distances in meters. Start each method in a separate process to load the correct upstream `rrnco` module.

```bash
python -m pip install rl4co==0.6.0 polyline orjson hydra-colorlog pyarrow
python learning/road/run.py --model rrnco-radar --view vrptw \
  --source ../RADAR --checkpoint ../RADAR/RRNCO_radar/checkpoints/radar/rcvrptw/epoch_199.ckpt \
  --instance "$INSTANCE" --out radar-vrptw.json
```

| Model argument | View | `--source` | `--checkpoint` |
| --- | --- | --- | --- |
| rrnco | cvrp / vrptw | real-routing-nco | `epoch_199.ckpt` under rcvrp or rcvrptw in the [authors' model repository](https://huggingface.co/ai4co/rrnco/tree/main/checkpoints) |
| rrnco-radar | cvrp / vrptw | RADAR | `epoch_199.ckpt` for the corresponding view under `RRNCO_radar/checkpoints/radar` |
| matnet-radar | cvrp | RADAR | `checkpoint-2100.pt` extracted from the [authors' ACVRP weights](https://github.com/yihang0410/RADAR/tree/main/Matnet_radar) |

Add `--train-step` to sample one multistart batch and perform one Adam update using the mean return across starting points within the instance as the baseline. The JSON records the loss, gradient norm before clipping and largest change in a parameter with a gradient. Replay uses the routes sampled before the update. Updated weights remain local to the process for this training check. The default is greedy decoding with frozen weights. MatNet also supports `--random-smoke` for checking the interface without a checkpoint.

RRNCO and its RADAR variant follow the authors' generator with latitude first, longitude second and separate min-max scaling per axis. The original environment applies min-max normalization to distances per instance. Demand is scaled by actual vehicle capacity. For VRPTW, shift times to the start of the depot shift, then scale windows, service durations and arc travel times by the longest directed travel time in the instance. The MatNet environment scales road distances by the longest arc. Its original model retains matrix standardization and SVD encoding. Independent replay always checks actual distances and feasibility.

RRNCO uses the authors' Lightning checkpoint format, which contains serialized Python objects. Load only trusted files from the authors. The policy loader requires an exact match for all parameters. Debug runs use one fixed instance, one seed and no augmentation.

Chicago verification used Python 3.11, RL4CO 0.6.0, Torch 2.15.0, TorchRL 0.15.0 and TensorDict 0.15.6. Each RRNCO inference checkpoint's local SHA-256 digest matched the Git LFS OID in the published repository.

| Problem | File and release revision | SHA-256 |
|---|---|---|
| rCVRP | [epoch_199.ckpt](https://huggingface.co/ai4co/rrnco/blob/82fdd8bf721bcb5c77ada3ef439922f3446c839f/checkpoints/rcvrp/epoch_199.ckpt) | e4e3ce1356ee8cfc6d30f4c0c7780a215a81851c5849b067c2f5c569d4dcf5d0 |
| rCVRPTW | [epoch_199.ckpt](https://huggingface.co/ai4co/rrnco/blob/adaf653c459fd3fa71fee762f1c3ad6d7c6c05e2/checkpoints/rcvrptw/epoch_199.ckpt) | b1ff3191ee2f28c19e4807748b3c1b83522e1e96c6fb7bf9238442cf859464b3 |

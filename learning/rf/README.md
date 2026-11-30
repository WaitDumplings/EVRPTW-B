# RouteFinder RF-TE

Run from the benchmark repository using a dedicated Python 3.11 environment. Install the pinned RouteFinder checkout created by learning/fetch_sources.py with pip install -e .deps/learning/routefinder (use its actual checkout path). Download the [author RF-TE Cus100 checkpoint](https://huggingface.co/ai4co/routefinder/resolve/main/checkpoints/100/rf-transformer.ckpt). The loader constructs the author's rf-transformer-100 policy and strictly matches every policy parameter. Use only a trusted author checkpoint.

```bash
python learning/rf/run.py "$INSTANCE" --view cvrp --checkpoint "$RF_CKPT" --out outputs/rf-cvrp.json
python learning/rf/run.py "$INSTANCE" --view vrptw --checkpoint "$RF_CKPT" --out outputs/rf-vrptw.json
python learning/rf/run.py "$INSTANCE" --view vrptw --checkpoint "$RF_CKPT" --train-smoke --out outputs/rf-vrptw-step.json
python replay.py --input "$INSTANCE" --routes outputs/rf-vrptw-step.json
```

For local interface debugging replace `--checkpoint "$RF_CKPT"` with `--random-init`. The one-instance smoke performs a sampled REINFORCE update with a zero baseline on the train split; exported routes precede the update. A greedy run uses one rollout. Neither is a performance protocol.

Both views project coordinates to one local XY frame with one length scale and divide demand by the actual vehicle capacity. The road mask and reward use directed lookups. Distance reward divides metres by the maximum instance arc. VRPTW maps the depot operating window to [0, 4.6], the default horizon in the author's generator, with the same seconds conversion for travel, service and waiting. Masks include the return to depot. The encoder receives original RF feature channels. CVRP uses the normalized arc distance at unit speed for its clock (windows unrestricted). Replay evaluates original units.

Chicago Cus100 local runs use the published checkpoint, SHA-256 `eb09cee46108bac04012c2702f7cd4aac64341064167363255f02f2e63167f90` (20,147,300 bytes), checked against its LFS pointer. See examples/ for both views and update modes. The checkpoint stores old TorchRL spec objects in unused trainer metadata; the loader discards these spec types and applies the complete policy state strictly. Tested on Python 3.11, Torch 2.15.0, RL4CO 0.7.0.

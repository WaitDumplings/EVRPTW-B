"""One host. One RF-TE CVRP job. Map each worker to one GPU before Torch imports."""
import argparse
import os
from pathlib import Path


def main(customers):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fresh", "resume"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--microbatch", type=int, default=1 if customers == 500 else 6, help="original instances per worker and forward")
    parser.add_argument("--accumulation", type=int, default=13 if customers == 500 else 1, help="forwards per full Adam update")
    parser.add_argument("--global-batch", type=int, help="allow a shorter last microbatch on each GPU")
    if customers == 1000:
        parser.add_argument("--lr", type=float, default=1e-4, choices=(1e-4, 5e-5))
    parser.add_argument("--pause-after", type=int, choices=range(50, 1000, 50),
                        help="Exit cleanly after publishing this validation. Omit to continue.")
    parser.add_argument("--smoke", action="store_true", help="isolated run, one update per invocation")
    parser.add_argument("--cpu", action="store_true", help="Gloo/FP32 smoke tests only")
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if int(os.environ.get("LOCAL_WORLD_SIZE", "1")) != world or int(os.environ.get("RANK", "0")) != rank:
        parser.error("Use one host with torchrun --standalone")
    if world not in (1, 2, 4) or (not args.smoke and (world != 4 or args.cpu)):
        parser.error("Training needs four GPU workers. Smoke tests allow one, two or four workers.")
    if min(args.microbatch, args.accumulation) < 1:
        parser.error("Microbatch and accumulation must be positive")
    capacity = world * args.microbatch * args.accumulation
    if args.global_batch is None:
        args.global_batch = capacity
    if args.global_batch % world or not capacity - world * args.microbatch < args.global_batch <= capacity:
        parser.error("Global batch must split equally and use the specified number of forwards")
    if args.smoke and args.pause_after:
        parser.error("Smoke tests cannot pause at validation boundaries")
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
        devices = [d.strip() for d in devices[:world]]
        if len(set(devices)) != world or not all(devices):
            parser.error("Specify a distinct visible GPU per worker")
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
    root = Path(__file__).resolve().parents[2]
    os.environ["EVRPTWD_READER"] = str(root / f"scripts/rf_cus{customers}/reader")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if customers == 500:
        from learning.rf_cus500.train import run
    else:
        from learning.rf_cus1000.train import run
    run(args, rank, world)

"""One host. One RF-TE CVRP job. Map each worker to one GPU before Torch imports."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fresh", "resume"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--microbatch", type=int, default=1, help="original instances per worker and forward")
    parser.add_argument("--accumulation", type=int, default=13, help="forwards per full Adam update")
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
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
        devices = [d.strip() for d in devices[:world]]
        if len(set(devices)) != world or not all(devices):
            parser.error("Specify a distinct visible GPU per worker")
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
    root = Path(__file__).resolve().parents[2]
    os.environ["EVRPTWD_READER"] = str(root / "scripts/rf_cus500/reader")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from .train import run
    run(args, rank, world)


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Training settings validated on four 11 GiB RTX 2080 Ti cards. Run from the repository root.
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 500|1000 fresh|resume --data DIR --out DIR [--smoke]" >&2
    exit 2
fi
size=$1
shift
case "$size" in
    500) opts=(--microbatch 5 --accumulation 3 --global-batch 52) ;;
    1000) opts=(--microbatch 6 --accumulation 1 --global-batch 24 --lr 1e-4) ;;
    *) echo "Expected 500 or 1000 customers" >&2; exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"
export PYTHONHASHSEED=1234 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=offline HF_HUB_OFFLINE=1
exec python -m torch.distributed.run --standalone --nproc-per-node=4 \
    -m "learning.rf_cus$size" "${opts[@]}" "$@"

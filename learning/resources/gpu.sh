#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=GPU-2b152219-8d5f-2a1c-c230-df45655d433a
export EVRPTWD_READER="$PWD/.deps/learning/EVRPTW-D-HF"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec flock /tmp/evb-cus100-2080ti-1.compute.lock "$@"

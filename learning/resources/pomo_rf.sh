#!/usr/bin/env bash
# Reproduce the author-policy short measurements on the single reserved GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
model=${1:?pomo or rf}
view=${2:?cvrp or vrptw}
size=${3:-standard}
run=outputs/cus100-2080ti
case "$model" in
  pomo) env_cmd=("${POMO_PYTHON:-/home/npg/miniconda3/envs/maojie/bin/python}"); author_batches=(32 64) ;;
  rf) rf_python=${RF_PYTHON:-/data/Maojie/EVRPTW_DB/cus100-resource-env/native-gpu27/bin/python}
      env_cmd=(env "PYTHONPATH=$PWD/.deps/learning/routefinder:${RF_DEPENDENCIES:-/data/Maojie/EVRPTW_DB/cus100-resource-env/native-gpu27-deps}" "$rf_python")
      author_batches=(32 64 128 256) ;;
  *) exit 2 ;;
esac
case "$size" in
  standard) opts=(--batch 1 2 4 8 16 --out "$run/pr/$model-$view.json") ;;
  accum) opts=(--batch 128 --accumulation 2 --phases train --manifest "$run/pr/manifest-large.json" --out "$run/pr/$model-$view-accum.json") ;;
  large) opts=(--batch "${author_batches[@]}" --phases train --manifest "$run/pr/manifest-large.json" --out "$run/pr/$model-$view-large.json") ;;
  *) exit 2 ;;
esac
exec bash learning/resources/gpu.sh "${env_cmd[@]}" learning/resources/pomo_rf_measure.py --model "$model" --view "$view" "${opts[@]}"

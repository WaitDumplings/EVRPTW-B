#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
envdir=${ROAD_GPU_ENV_ROOT:-/data/Maojie/EVRPTW_DB/cus100-resource-env}
method=$1
view=$2
shift 2
dir=outputs/cus100-2080ti/road
mkdir -p "$dir"
python_bin=${ROAD_GPU_PYTHON:-"$envdir/native-gpu27/bin/python"}
package_paths=${ROAD_GPU_PYTHONPATH-"$envdir/road-packages:$envdir/native-gpu27-deps"}
exec bash learning/resources/gpu.sh env PYTHONPATH="$package_paths" "$python_bin" learning/resources/road.py --model "$method" --view "$view" --out "$dir/$method-$view.json" "$@"

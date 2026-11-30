#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
job=$1
shift
case "$job" in
  pomo-cvrp) exec /home/npg/miniconda3/envs/maojie/bin/python "$@" ;;
  rf-*) root="${RESOURCE_ENV_ROOT:-/data/Maojie/EVRPTW_DB/cus100-resource-env}"
        export PYTHONPATH="$PWD/.deps/learning/routefinder:$root/native-gpu27-deps${PYTHONPATH:+:$PYTHONPATH}"
        exec "$root/native-gpu27/bin/python" "$@" ;;
  *) exit 2 ;;
esac

#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
py=/home/npg/miniconda3/envs/maojie/bin/python
dir=outputs/campaign-v1/cus500/ev
mkdir -p "$dir"
name=$1
starts=1
if [[ "$name" = terran ]]; then starts=100; fi
measure () {
  local phase=$1 batch=$2 trajectories=$3 out="$dir/$name-$1-b$2-s$3"
  if [[ -f "$out.json" ]] && "$py" -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["status"] not in ("ok","oom"))' "$out.json"; then return; fi
  bash learning/resources/gpu.sh "$py" -u learning/campaign/ev_probe500.py "$name" "$phase" "$batch" "$trajectories" > "$out.log" 2>&1
}
measure infer 1 "$starts"
for b in 1 2 4 8; do
  measure train "$b" "$starts"
  if ! "$py" -c 'import json,sys;d=json.load(open(sys.argv[1]));s=[r for r in d["updates"] if not r["warmup"]];sys.exit(not(d["status"]=="ok" and max(x["reserved_mib"] for x in s)<7200))' "$dir/$name-train-b$b-s$starts.json"; then
    break
  fi
  if [[ "$name" = terran && "$b" -gt 1 ]] && "$py" -c 'import json,sys; a,b=([u for u in json.load(open(f))["updates"] if not u["warmup"]] for f in sys.argv[1:]);rate=lambda s:sum(u["instances"] for u in s)/sum(u["seconds"] for u in s);sys.exit(not(all(u["truncated"] for u in b) and rate(b)<rate(a)))' "$dir/$name-train-b1-s$starts.json" "$dir/$name-train-b$b-s$starts.json"; then
    break
  fi
done
if [[ "$name" = chen ]] && ! "$py" -c 'import json,sys;d=json.load(open(sys.argv[1]));sys.exit(not any(u.get("stage")=="hard" for u in d["updates"]))' "$dir/chen-train-b1-s1.json"; then
  measure hard 1 1
fi
if [[ "$name" = terran ]] && "$py" -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["status"] not in ("oom",))' "$dir/$name-train-b1-s100.json"; then
 for n in 32 8 1; do
  measure train 1 "$n"
  if "$py" -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["status"]!="ok")' "$dir/$name-train-b1-s$n.json"; then
    measure infer 1 "$n"
    measure train 2 "$n"
    break
  fi
 done
fi

"""Check that the exported tables, schedules, references and GPU identity agree."""
import csv
import json
import re
from pathlib import Path

from measurements import OUT

def read(p):
    return json.loads(p.read_text())

def table(path):
    with path.open() as h:
        return list(csv.DictReader(h))

def main():
    md=OUT / "REPORT.zh-CN.md"
    paths=re.findall(r"\]\(([^)]+)\)", md.read_text())
    missing=[p for p in paths if "://" not in p and not (md.parent /p).exists()]
    assert not missing,missing
    data=table(OUT/"budget.csv")
    val=table(OUT/"inference.csv")
    assert len(data)==13 and len(val)==8
    assert sum(int(r['scenario_examples']) for r in data)==1100000
    assert sum(int(r['scenario_validations']) for r in data)==110
    for row in data:
        assert (OUT/row['receipt']).is_file()
        assert float(row["whole_probe_reserved_mib"])<10000
        assert float(row["instances_s"]) == int(row["cycle_raw_instances"])/float(row["seconds_per_cycle"]) or abs(float(row["instances_s"])*float(row["seconds_per_cycle"])-int(row["cycle_raw_instances"])) < 1e-8
    for row in val:
        assert int(row['valid'])==int(row['attempts'])==10
        assert int(row['feasible_candidates'])==int(row['total_candidates'])
        assert read(OUT/row['receipt'])['checkpoint_sha256']==row['checkpoint_sha256']
    sch=read(OUT/"schedule.json"); jobs=sch["task_hours"]
    assert len(jobs)==11
    for s in sch['schedules']:
        assert sorted(m for card in s['cards_jobs'] for m in card)==sorted(jobs)
        assert abs(max(sum(jobs[j] for j in card) for card in s['cards_jobs'])-s['hours'])<1e-7
    hist=read(OUT/'historical-public.json')
    assert hist['valid_routes']==19 and hist['max_absolute_distance_delta_m']==0
    assert read(OUT/'audit.json')['checked']==106
    assert read(OUT/'environment.json')['device_visible']=="GPU-2b152219-8d5f-2a1c-c230-df45655d433a"
    print("OK: report links, 19 historical routes, 106 independent replays, 8 inference rows, 13 training stages, 11 jobs, 110 passes and 3 schedules.")

if __name__=="__main__":
    main()

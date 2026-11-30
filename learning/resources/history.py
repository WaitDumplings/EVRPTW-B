"""Recheck all committed routes; distinguish exact input identity from numerical agreement."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from replay import evaluate
from runtime import file_hash,load_view,write_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    receipts=[p for folder in ('examples/learning-chicago','learning/ev/examples','learning/rf/examples','learning/road/receipts') for p in sorted((ROOT/folder).glob('*.json'))]
    assert len(receipts)==19
    views={}
    records=[]
    digest=file_hash(args.instance)
    for p in receipts:
        r=json.loads(p.read_text()); view=r['view']
        if view not in views:
            views[view]=load_view(args.instance,view)
        task=views[view]
        new=evaluate(task,r['routes']); nominal=r.get('replay',r)
        assert new['valid'] and new['customers']==100
        records.append({'receipt':str(p.relative_to(ROOT)),'receipt_sha256':file_hash(p),'view':view,
            'recorded_input_id':r['instance_id'],'recorded_input_sha256':r['sha256'],
            'exact_input_identity':digest==r['sha256'] and task.info['instance_id']==r['instance_id'],
            'recomputed':new,'distance_delta_m':new['distance_m']-nominal['distance_m']})
    write_json(args.out,{'path':str(args.instance.resolve()),'input_sha256':digest,'actual_instance_id':next(iter(views.values())).info['instance_id'],
                         'valid_routes':len(records),'exact_identity_count':sum(r['exact_input_identity'] for r in records),'max_absolute_distance_delta_m':max(abs(r['distance_delta_m']) for r in records),'rows':records})
if __name__=='__main__': main()

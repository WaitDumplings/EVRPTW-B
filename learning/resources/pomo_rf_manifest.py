"""Extend the common probe order when testing author-size batches."""
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def main():
    run = Path('outputs/cus100-2080ti')
    manifest = json.loads((run / 'manifest.json').read_text())
    data = Path(manifest['dataset'])
    rows = pq.read_table(data / 'index.parquet', filters=[('n','=',100), ('split','=','train')]).to_pylist()
    queues = {city: [] for city in manifest['cities']}
    for row in rows:
        queues[row['city']].append(row)
    for queue in queues.values():
        queue.sort(key=lambda row: hashlib.sha256(('evb-cus100-resources-v1/' + row['instance_id']).encode()).digest())
    combined = []
    for i in range(80):
        for city in manifest['cities']:
            row = queues[city][i]
            combined.append(dict(city=city,instance_id=row['instance_id'],path=str(data/row['path']),sha256=row['sha256'],solver_input_sha256=row['solver_input_sha256'],n=100,split='train'))
    assert combined[:len(manifest['train'])] == manifest['train']
    manifest['train'] = combined
    out = run / 'pr/manifest-large.json'
    out.write_text(json.dumps(manifest,indent=2)+'\n')
    print(out, len(combined))


if __name__ == '__main__':
    main()

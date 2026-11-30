"""Tabulate the raw public-Cus100 inference and complete-update receipts."""
import csv
import json
from pathlib import Path
from statistics import mean


RUN = Path('outputs/cus100-2080ti/pr')


def load(path):
    return json.loads(path.read_text())


def main():
    summary = []
    sweep = []
    for model,view in [('pomo','cvrp'),('rf','cvrp'),('rf','vrptw')]:
        name = f'{model}-{view}'
        main = load(RUN / f'{name}.json')
        cases = [case for batch in main['val'] for case in batch['cases']]
        distances = [case['replay']['distance_m'] / 1000 for case in cases if case['feasible']]
        val_seconds = sum(batch['e2e_s'] for batch in main['val'])
        summary_row = dict(model=model, view=view, training='author-checkpoint fine-tune',
                           author_batch=main['config']['author_batch'], load_s=main['load_s'],
                           val_attempted=len(cases), val_feasible=len(distances),
                           val_feasible_candidates=sum(case['feasible_candidates'] for case in cases),
                           val_candidates=sum(case['candidates'] for case in cases),
                           val_mean_km=mean(distances), val_sum_km=sum(distances),
                           val_max_reward_error_m=max(case['max_reward_error_m'] for case in cases),
                           val_10_model_sync_s=sum(batch['model_sync_s'] for batch in main['val']),
                           val_10_e2e_s=val_seconds, val_300_e2e_est_s=300 * val_seconds / len(cases),
                           val_peak_alloc_mib=max(batch['peak_allocated_mib'] for batch in main['val']),
                           val_peak_reserved_mib=max(batch['peak_reserved_mib'] for batch in main['val']))
        for label in (['','-large'] if model == 'pomo' else ['','-large','-accum']):
            path = RUN / f'{name}{label}.json'
            for point in load(path)['train']:
                microbatch,accumulation = point['microbatch'],point['accumulation']
                record = dict(model=model,view=view,receipt=path.name,microbatch=microbatch,
                              accumulation=accumulation,effective_batch=point['effective_batch'],status=point['status'],
                              timed_updates=len(point['updates']))
                if point['status'] == 'ok':
                    updates = point['updates']
                    assert all(len(batch['cases'])==point['effective_batch'] for batch in updates)
                    assert all(batch['update']['grad_norm']>0 and batch['update']['parameter_delta']>0 for batch in updates)
                    all_times = [batch['e2e_s'] for batch in updates]
                    rate = point['instances_per_second']
                    record.update(update_s=mean(all_times),update_min_s=min(all_times),update_max_s=max(all_times),
                                  raw_instances_per_s=rate,est_gpu_h_per_10000=10000 / rate / 3600,
                                  peak_alloc_mib=max(batch['peak_allocated_mib'] for batch in updates),
                                  peak_reserved_mib=max(batch['peak_reserved_mib'] for batch in updates))
                    if (model=='pomo' and microbatch==64) or (model=='rf' and accumulation==2):
                        summary_row.update({k:record[k] for k in ('receipt','microbatch','accumulation','effective_batch','update_s','update_min_s','update_max_s','raw_instances_per_s','est_gpu_h_per_10000','peak_alloc_mib','peak_reserved_mib')})
                else:
                    record['error'] = point.get('error','')
                sweep.append(record)
        assert 'microbatch' in summary_row
        summary.append(summary_row)
    for filename,rows in [('summary.csv',summary),('sweep.csv',sweep)]:
        with (RUN / filename).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
        print(RUN / filename)


if __name__=='__main__':
    main()

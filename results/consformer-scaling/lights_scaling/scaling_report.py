"""Validate matched runs and render compact, seed-level summaries from remote receipts."""
from collections import defaultdict
import csv
import json
import math
from statistics import mean, stdev

from launch_scaling import REC

DISPLAY = {'dedicated': 'Dedicated parity', 'godel': 'Gödel', 'lukasiewicz': 'Łukasiewicz', 'product': 'Product'}


def write_csv(name, fields, records):
    path = REC / name
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def collect(plan):
    config = json.loads((REC / 'source/config.json').read_text())
    meta = config['inputs']
    initial = {}
    records = []
    for i, lane in enumerate(plan['lanes'], 1):
        path = REC / f'lane{i}_results.json'
        if not path.exists():
            continue
        runs = json.loads(path.read_text())['runs']
        assert len(runs) <= len(lane)
        for expected, r in zip(lane, runs):
            assert all(r[k] == v for k,v in expected.items())
            assert not r['smoke'] and r['actual_parameters'] == expected['parameters']
            assert r['updates'] == config['updates'] and r['validation_checks'] == 17
            assert 0 <= r['zero_grad_steps'] < r['updates'] and math.isfinite(r['initial_validation_loss'])
            assert r['selected_update'] in {64, *range(256, config['updates']+1, 256)}
            assert math.isfinite(r['validation_loss']) and r['validation_sha256'] == meta['valid_sha256']
            assert r['train_order_sha256'] == meta['schedules'][str(r['seed'])][str(r['train_count'])]
            key = (r['width'], r['layers'], r['seed'])
            assert initial.setdefault(key, r['initial_weights_sha256']) == r['initial_weights_sha256']
            for size, digest in [('5',meta['test_sha256']),('7',meta['transfer_sha256'])]:
                s = r['scores'][size]
                assert s['total'] == 2048 and s['sha256'] == digest
                assert 0 <= s['solved'] <= s['total'] and s['solved'] == s['by_step']['2048']
                assert 0 <= s['mean_best_errors'] <= int(size)**2
                records.append(dict(**expected, test_size=size, selected_update=r['selected_update'],
                                    initial_validation_loss=r['initial_validation_loss'], zero_grad_steps=r['zero_grad_steps'],
                                    zero_grad_pct=100*r['zero_grad_steps']/r['updates'],
                                    validation_loss=r['validation_loss'], solved=s['solved'], total=s['total'],
                                    solve_pct=100*s['solved']/s['total'], mean_best_errors=s['mean_best_errors'],
                                    train_seconds=r['train_seconds'], test_seconds=s['seconds'],
                                    checkpoint=r['checkpoint'], checkpoint_sha256=r['checkpoint_sha256']))
    fields = list(plan['lanes'][0][0]) + ['test_size','selected_update','initial_validation_loss','validation_loss',
                                      'zero_grad_steps','zero_grad_pct','solved','total',
                                      'solve_pct','mean_best_errors','train_seconds','test_seconds',
                                      'checkpoint','checkpoint_sha256']
    write_csv('per_seed.csv', fields, records)
    return records


def summarize(records):
    groups = defaultdict(dict)
    for r in records:
        key = (r['label'],r['method'],r['test_size'])
        groups[key][r['form'],r['seed']] = r
    rows = []
    for (label, method, size), pairs in groups.items():
        seeds = sorted({s for _,s in pairs})
        for form in ['standard','nll','nll_minus_standard']:
            row = dict(label=label, method=method, test_size=size, form=form)
            for metric in ['solve_pct','mean_best_errors','zero_grad_pct']:
                if form == 'nll_minus_standard':
                    values = [pairs['nll',s][metric] - pairs['standard',s][metric] for s in seeds
                              if ('nll',s) in pairs and ('standard',s) in pairs]
                else:
                    values = [pairs[form,s][metric] for s in seeds if (form,s) in pairs]
                row.update(n=len(values))
                row[metric] = mean(values) if values else None
                row[metric + '_sd'] = stdev(values) if len(values) > 1 else None
            if row['n']:
                rows.append(row)
    write_csv('summary.csv', ['label','method','test_size','form','n','solve_pct','solve_pct_sd',
                              'mean_best_errors','mean_best_errors_sd','zero_grad_pct','zero_grad_pct_sd'], rows)
    return rows


def render(plan, status):
    records = collect(plan)
    rows = summarize(records)
    count = len(records)//2
    lines = ['# Lights Out scaling study', '', status['stage'] + '.', '',
             f"Updated {status['updated_at']}. {count}/{plan['total_runs']} models have both test scores.",
             '', 'The scaling study runs independently of MaxCut. CPU checks and one H100 benchmark at the smallest and largest sizes precede 32 single-H100 jobs. Each job trains and scores four models. Submitted jobs run independently on EAI. The Mac refreshes this table while awake, logged in and connected.', '',
             '[Study design](../../lights_scaling/PROTOCOL.md) · [Full configuration](source/config.json) · [Per-seed scores](per_seed.csv) · [Means, sample SD and paired changes](summary.csv) · [Job receipts](observation.json)', '']
    if status['jobs']:
        if count:
            lines += ['## Training diagnostics', '',
                      'The table counts updates with an exactly zero gradient norm before clipping. '
                      'Each entry averages the per-model percentages for the completed runs of that size and loss. '
                      'The per-seed file records validation loss at initialization and for the selected checkpoint.', '',
                      '| Configuration | Loss | Runs | Zero-gradient updates (%) |',
                      '|---|---|---:|---:|']
            for label in [*plan['architectures'], 'original_data']:
                for form in ['standard','nll']:
                    rates = [r['zero_grad_pct'] for r in records if r['test_size']=='5' and r['label']==label
                             and r['form']==form]
                    if rates:
                        variability = f' ± {stdev(rates):.2f}' if len(rates)>1 else ''
                        lines.append(f'| {label} | {form} | {len(rates)} | {mean(rates):.2f}{variability} |')
            lines += ['', 'Spread is the sample standard deviation across methods and seeds in that row.', '']
        lines += ['## Workers','']
        workers = [j for j in status['jobs'] if j['arm'].startswith('lane')]
        if workers:
            active = [j for j in workers if j['state'] == 'RUNNING']
            queued = sum(j['state'] in {'QUEUED','QUEUING'} for j in workers)
            done = sum(j['state'] == 'SUCCEEDED' for j in workers)
            training = [j['metrics'] for j in active if 'update' in j.get('metrics', {})]
            scoring = sum(j.get('stage','').startswith('scoring_') for j in active)
            devices = set()
            for job in active:
                runtime = REC / (job['arm'] + '_runtime.json')
                if runtime.exists():
                    info = json.loads(runtime.read_text())
                    if 'H100' in info['device'] and info['kernel']['norm'] > 0 and info.get('device_uuid'):
                        devices.add(info['device_uuid'])
            lines += [f"{len(active)} running · {queued} queued · {done} finished · "
                      f"{len(workers) - len(active) - queued - done} other states. "
                      f"[H100 benchmark](benchmark_results.json) · [Run manifest](plan.json)", '']
            lines += [f"{len(devices)} distinct H100s have passed the gradient check in currently running jobs. "
                      f"{len(training)} workers report training updates and {scoring} report scoring progress. "
                      "Zero-gradient counts cover the current model through its last reported update.", '']
        if (REC / 'STARTUP.md').exists():
            lines += ['[Gradient counts for the first 64 updates on each worker](STARTUP.md)', '']
        lines += ['| Worker | Scheduler | Latest stage | Update or boards | Zero-gradient steps | Job ID |','|---|---|---|---:|---:|---|']
        for job in status['jobs']:
            metrics = job.get('metrics', {})
            step = metrics.get('update', metrics.get('boards', '—'))
            lines.append(f"| {job['arm']} | {job['state']} | {job.get('stage','—')} | {step} | {metrics.get('zero_grad_steps','—')} | {job['job_id']} |")
    for size, heading in [('5','5×5 held-out puzzles'), ('7','7×7 transfer')]:
        subset = [r for r in rows if r['test_size']==size and r['form']!='nll_minus_standard']
        if not subset:
            continue
        lines += ['', '## ' + heading, '', 'Each row reports the mean and sample SD across completed seeds. A single seed has no SD estimate. Fewer remaining errors is better.', '',
                  '| Configuration | Method | Loss | Seeds | Solved (%) | Best remaining lamp errors |',
                  '|---|---|---|---:|---:|---:|']
        for r in subset:
            def fmt(key):
                suffix = f" ± {r[key+'_sd']:.3f}" if r['n'] > 1 else ''
                return f'{r[key]:.3f}' + suffix
            lines.append(f"| {r['label']} | {DISPLAY[r['method']]} | {r['form']} | {r['n']} | {fmt('solve_pct')} | {fmt('mean_best_errors')} |")
    lines += ['', f"Remote mount `snow.home.leo_boisvert` · `{plan['base']}`"]
    tmp = REC / 'REPORT.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(REC / 'REPORT.md')
    return count

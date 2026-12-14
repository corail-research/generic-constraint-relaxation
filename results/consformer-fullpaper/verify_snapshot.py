"""Check only the completed experiment records, with no network access or new submissions."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
from statistics import mean,stdev
from paper_full.protocol import plan

here=Path(__file__).resolve().parent
base=here/'receipts/paper_full_v1'
def read(f):return json.loads((base/f).read_text())
def table(f):
    with (base/f).open() as fp:return list(csv.DictReader(fp))
def key(row):return tuple(str(row[k]) for k in ['task','size','method','objective','split'])

assert __debug__
for f,h in json.loads((here/'checksums.json').read_text()).items():
    assert hashlib.sha256((here/f).read_bytes()).hexdigest()==h,f
config=read('neural/plan.json')
assert config['lanes']==plan()
runs=table('runs.csv')
assert len(runs)==240 and {r['tag'] for r in runs}=={v['tag'] for lane in plan() for v in lane}
assert Counter(r['phase'] for r in runs)=={'1':120,'2':120}
audit=read('launch_audit.json')
assert audit['release_sha256']==config['sha256']
workers={r['lane']:r['job_id'] for r in table('jobs.csv') if r['gpu']=='1'}
assert len(audit['proofs'])==len(workers)==12
assert all(workers[r['lane']]==r['job_id'] and 'H100' in r['device'] and r['updates']>1 and r['first_gradient']>0 for r in audit['proofs'])
assert all(workers[r['lane']]==r['job_id'] for r in runs)
assert read('neural/preflight_results.json')['completed']==48 and read('validation2/validation_results.json')['completed']==31
assert len(table('constraints.csv'))==60 and all(r['all_solutions_passed']=='True' for r in table('constraints.csv'))
history=table('existing_per_seed.csv')
assert len(history)==155 and len({r['checkpoint_sha256'] for r in history})==90
assert len({(r['study'],key(r)[:-1],r['seed']) for r in history})==105
paper=read('paper_targets.json')
assert paper['sha256']==config['paper_sha256']
comparison=table('comparison.csv')
assert len(set(map(key,comparison)))==len(comparison)==89
solvers=table('cp_sat.csv')
assert len(solvers)==17
fresh=table('new_per_seed.csv')
assert len(fresh)==len({(row['tag'],row['split']) for row in fresh})==360
results={(r['tag'],r['split']):r for r in fresh}
assert all(r['case_status']=='scored' for r in runs)
assigned={r['tag']:r for r in runs}
inputs={(r['task'],r['size'],r['split']):r['input_sha256'] for r in solvers}
assert len(inputs)==17
checkpoints={}
for i,lane in enumerate(config['lanes'],1):
    name='lane'+str(i)
    status=read(f'neural/{name}_status.json')
    output=read(f'neural/{name}_results.json')
    assert status['job_id']==workers[name]==output['job_id']
    assert status['status']=='done' and status['exit_code']==0 and status['error'] is None
    assert status['target_metrics']['arms_completed']['met']
    assert status['metrics']['arms_completed']==output['completed']==len(output['runs'])==20
    assert output['verified'] and not output['smoke'] and 'H100' in output['device']
    for spec,run in zip(lane,output['runs'],strict=True):
        tag=spec['tag']
        assert run['tag']==tag and assigned[tag]['lane']==name
        assert run['steps']==spec['epochs']*((spec['train_count']+spec['batch']-1)//spec['batch'])
        assert len(run['sha256'])==len(run['result_sha256'])==64
        checkpoints.setdefault(run['sha256'],[]).append(spec)
        assert set(run['scores'])==({'id','ood'} if spec['phase']==1 else {'test'})
        for split,score in run['scores'].items():
            row=results[tag,split]
            assert key(row)==(spec['task'],str(spec['size']),spec['method'],'nll' if spec['nll'] else 'standard',split)
            assert int(row['seed'])==spec['seed'] and row['job_id']==workers[name]
            assert row['input_sha256']==score['sha256']==inputs[spec['task'],str(spec['size']),split]
            assert int(row['solved'])==score['solved'] and int(row['total'])==score['total']
            assert row['checkpoint_sha256']==run['sha256'] and row['result_sha256']==run['result_sha256']
            assert int(row['steps'])==run['steps'] and int(row['selected_epoch'])==run['epoch']
            assert int(row['fixed_solved'])==score.get('fixed_solved',score['solved'])==score['solved']
            assert float(row['fixed_pct'])==float(row['pct'])
            if spec['phase']==1:
                curve=[n for step,n in sorted((int(step),n) for step,n in score['by_step'].items())]
                assert curve==sorted(curve) and curve[-1]==score['fixed_solved']
assert len(checkpoints)==230 and len({row['result_sha256'] for row in fresh})==240
for specs in checkpoints.values():
    if len(specs)==1:continue
    assert len(specs)==2 and {s['method'] for s in specs}=={'dedicated','product'}
    assert len({(s['task'],s['seed']) for s in specs})==1
    assert all(s['task'].startswith('color') and not s['nll'] for s in specs)
for r in history+solvers+fresh:
    n=500 if r['split']=='test' else (1000 if r['split']=='id' else 18000) if r['task']=='sudoku' else 1200
    assert int(r['total'])==n and 0<=int(r['solved'])<=n and 100*int(r['solved'])/n==float(r['pct'])
for a,b in zip(paper['rows'],comparison,strict=True):
    assert all(str(v if v is not None else '')==b[k] for k,v in a.items())
    assert int(b['new_n'])==(1 if b['method']=='cpsat' else 5)
    for col,study in [('satnet','sudoku_satnet_select_5x6'),('neglog','neglog_sudoku_gc_v1'),('new',None),('fixed',None)]:
        selected=[r for r in history+solvers+fresh if r.get('study')==study and key(r)==key(a)]
        if col=='fixed':selected=[r for r in selected if r['task'].startswith('color') and 'fixed_pct' in r]
        values=[float(r['fixed_pct' if col=='fixed' else 'pct']) for r in selected]
        assert len(values)==int(b[col+'_n'])
        if values:
            assert mean(values)==float(b[col+'_pct'])
            if b['paper_pct']:assert float(b[col+'_delta_pp'])==mean(values)-float(b['paper_pct'])
        if len(values)>1:
            assert {int(r['seed']) for r in selected}==set(range(1479,1484))
            assert len(values)==5 and stdev(values)==float(b[col+'_sd'])
print('Verified 240 scored runs, 360 split scores, 12 worker exits, 89 comparison cells, 105 prior runs, 17 CP-SAT scores and 60 constraint checks.')

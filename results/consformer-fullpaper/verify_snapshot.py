"""Check only the frozen launch evidence, with no network access or new submissions."""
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
assert len(solvers)==16
for r in history+solvers:
    n=500 if r['split']=='test' else (1000 if r['split']=='id' else 18000) if r['task']=='sudoku' else 1200
    assert int(r['total'])==n and 0<=int(r['solved'])<=n and 100*int(r['solved'])/n==float(r['pct'])
for a,b in zip(paper['rows'],comparison,strict=True):
    assert all(str(v if v is not None else '')==b[k] for k,v in a.items())
    for col,study in [('satnet','sudoku_satnet_select_5x6'),('neglog','neglog_sudoku_gc_v1'),('new',None)]:
        values=[float(r['pct']) for r in history+solvers if r.get('study')==study and key(r)==key(a)]
        assert len(values)==int(b[col+'_n'])
        if values:assert mean(values)==float(b[col+'_pct'])
        if len(values)>1:assert len(values)==5 and stdev(values)==float(b[col+'_sd'])
print('Verified 240 runs, 12 workers, 89 comparison cells, 105 historical runs, 16 CP-SAT scores and 60 constraint checks.')

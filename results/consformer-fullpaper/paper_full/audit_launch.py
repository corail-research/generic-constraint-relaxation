"""Verify launch, independent finite progress, reference coverage and local report integrity."""
import csv,math,re
from collections import Counter
from pathlib import Path
from dispatch import TOP,sha,read,jobs
from refresh import registered
from protocol import plan,SEEDS
from targets import key,targets

def table(name):
    with (TOP/name).open() as f:return list(csv.DictReader(f))


def verify():
    snapshot=read(TOP/'observation.json')
    assert snapshot['scheduled'] and snapshot['last_success']==snapshot['observed_at'] and not snapshot['alerts']
    assert not (TOP/'monitor.err').read_text().strip()
    records=registered()
    rows=snapshot['records']
    assert all({k:r[k] for k in expect}==expect for expect,r in zip(records,rows,strict=True))
    gpu=[r for r in rows if r['gpu']]
    assert len(gpu)==12
    proofs=[]
    fingerprints={}
    for r,cases in zip(gpu,plan(),strict=True):
        assert r['state']=='RUNNING' and r['worker']=='running'
        assert len(cases)==20 and r['goal']==20
        path=TOP/'neural'/(r['lane']+'_startup.json')
        info=read(path)
        assert info['job_id']==r['job_id'] and info['case']==cases[0] and not info['smoke']
        assert 'H100' in info['device'] and info['steps']==1
        assert info['first_head_gradient']>0 and math.isfinite(info['first_loss'])
        t=cases[0]['task']
        assert fingerprints.setdefault(t,info['train'])==info['train']
        assert r['stage'].startswith(cases[0]['tag']) and r['metrics']['updates']>1
        assert math.isfinite(r['metrics']['loss']) and r['metrics']['first_head_gradient']==info['first_head_gradient']
        proofs.append(dict(lane=r['lane'],job_id=r['job_id'],device=info['device'],case=cases[0]['tag'],
                         first_gradient=info['first_head_gradient'],epoch=r['metrics']['epoch'],updates=r['metrics']['updates'],
                         loss=r['metrics']['loss'],observed_at=r['observed_at']))
    assert len(fingerprints)==3
    assert read(TOP/'neural/preflight_results.json')['completed']==48
    assert read(TOP/'validation2/validation_results.json')['completed']==31
    expected=targets()
    assert expected==read(TOP/'paper_targets.json')['rows']
    runs=table('runs.csv')
    assert {r['tag'] for r in runs}=={c['tag'] for cases in plan() for c in cases} and len(runs)==240
    assert Counter(r['phase'] for r in runs)=={'1':120,'2':120}
    assert Counter(int(r['seed']) for r in runs)=={seed:48 for seed in SEEDS}
    comparison=table('comparison.csv')
    assert len(comparison)==89
    for a,b in zip(expected,comparison,strict=True):
        assert all(str(v if v is not None else '')==b[k] for k,v in a.items())
    history=table('existing_per_seed.csv')
    assert len(history)==155 and len({r['checkpoint_sha256'] for r in history})==90
    constraints=table('constraints.csv')
    assert len(constraints)==60 and all(r['all_solutions_passed']=='True' for r in constraints)
    assert all((TOP/p).is_file() for p in re.findall(r'\]\(([^)]+)\)',(TOP/'REPORT.md').read_text()))
    assert set(r['lane'] for r in rows if r['state']=='RUNNING' and not r['gpu'])<= {'color10_ood'}
    receipt=dict(timestamp=snapshot['observed_at'],proofs=proofs,train_inputs=fingerprints,
        release_sha256=sha(TOP/'neural/release.tar.gz'),settings=48,runs=240,paper_cells=89,history_records=105,
        distinct_historical_digests=90,checks=31,job_count=len(rows),solvers_final=len(table('cp_sat.csv')))
    jobs.save_new(TOP/'launch_audit.json',receipt)
    print('Launch verified',receipt['timestamp'],len(proofs),'GPUs',sum(p['updates'] for p in proofs),'updates')
if __name__=='__main__':verify()

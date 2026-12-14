"""Verify terminal marker and compact scores independently of scheduler availability."""
from dispatch import TOP,jobs,read
from pathlib import Path
from datetime import datetime,timezone
import json,math,sys,tempfile
from review import eai


def collect(record):
    prefix=record['run_root'].removeprefix('/mnt/home')
    lane=record['lane']
    root=TOP/'neural'
    assert record['gpu']==1 and record['goal']==20
    listing=eai('data','content','ls',jobs.MOUNT,'--path',prefix,'--max-depth','1','--fields','name,size','--format','json')
    sizes={i['name']:i['size'] for i in map(json.loads,filter(str.strip,listing.splitlines()))}
    names=('status.json','results.json')
    if not all(n in sizes for n in names):return None
    assert 0<sizes['status.json']<10000 and 0<sizes['results.json']<=100000
    with tempfile.TemporaryDirectory(prefix='paper-results-') as tmp:
        for n in names:
            eai('data','pull',jobs.MOUNT,prefix+'/'+n+':'+n,tmp)
            assert (Path(tmp)/n).stat().st_size==sizes[n]
        status,result=[read(Path(tmp)/n) for n in names]
    assert not Path(tmp).exists()
    assert status['job_id']==result['job_id']==record['job_id'] and status['experiment_id']==record['name']
    assert status['status']=='done' and status['exit_code']==0 and not status['error'] and status['ended_at']
    assert status['stage']=='verified_'+lane and status['target_metrics']['arms_completed']['met']
    assert result['verified'] and not result['smoke'] and 'H100' in result['device']
    runs=result['runs']
    assert len(runs)==result['completed']==status['metrics']['arms_completed']==record['goal']
    cases=read(root/'plan.json')['lanes'][int(lane[4:])-1]
    assert [c['tag'] for c in cases]==[r['tag'] for r in runs]
    assert all(r['steps']==c['epochs']*math.ceil(c['train_count']/c['batch']) for r,c in zip(runs,cases,strict=True))
    partial=root/(lane+'_summary.json')
    if partial.exists():
        prior=read(partial)
        assert prior==runs[:len(prior)],lane
    jobs.atomic_json(root/(lane+'_status.json'),status)
    jobs.atomic_json(root/(lane+'_results.json'),result)
    jobs.atomic_json(partial,runs)
    return dict(worker='done',stage=status['stage'],metrics=status['metrics'],updated_at=status['updated_at'],
                heartbeat_at=status['heartbeat_at'],metrics_updated_at=status['metrics_updated_at'],ended_at=status['ended_at'],
                evidence='remote_status_and_results',exit_code=status['exit_code'],files_bytes=sum(sizes[n] for n in names))


if __name__=='__main__':
    from refresh import registered,ThreadPoolExecutor,lock
    with lock(TOP,'refresh'):
        def verify(r):
            row=collect(r)
            print(r['lane'],row['ended_at'],row['metrics'],row['files_bytes'])
        with ThreadPoolExecutor(3) as pool:list(pool.map(verify,[r for r in registered() if r['gpu']]))

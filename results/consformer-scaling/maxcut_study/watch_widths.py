"""Read-only pilot refresh. All model files and assignments stay on the EAI mount."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys
from launch_widths import REC, ROOT, jobs, observe_job, read
from width_plan import WIDTHS, GRAPHS
sys.path.insert(0,str(ROOT/'new_classes'))
from observe_study import compact

PLAN=read(REC/'plan.json')
BENCH=read(REC/'benchmark_results.json')


def worker(i):
    name=f'lane{i}'
    cases=PLAN['lanes'][i-1]
    p=REC/(name+'_job.json')
    try:
        job=read(p)
        assert job['name']==PLAN['campaign']+'_'+name and job['account']==PLAN['account']
        state=observe_job(p,REC,name)
        if state['state'] in ('QUEUED','QUEUING','STARTING'):return state
        runtime=REC/(name+'_runtime.json')
        if runtime.is_file():
            r=read(runtime)
            assert 'H100' in r['device'] and 'GPU-' in r['smi'] and r['train_graphs']==9000 and r['validation_graphs']==1000
            state['gpu']=r['smi'].split(',')[1].strip()
        scores=REC/(name+'_results.json')
        if state['state']=='RUNNING' and state.get('worker') in ('running','done'):
            prefix=PLAN['base'].removeprefix('/mnt/home')+'/'+name
            current=compact(prefix,'results.json')
            if current is not None:jobs.atomic_json(scores,current)
        elif state['state']=='SUCCEEDED':
            assert state.get('worker')=='done' and state['metrics']['arms_completed']==len(cases)
            assert read(REC/(name+'_status.json'))['target_metrics']['arms_completed']['met']
            assert state.get('gpu') and scores.exists()
            current=read(scores)
        else:
            return state
        state['completed']=0
        if current is None:return state
        runs=current['runs']
        assert current['verified'] and len(runs)==current['completed']<=len(cases)
        assert current['iterations']==BENCH['iterations']
        for c,r in zip(cases,runs):
            assert all(c[k]==r[k] for k in ['task_id','width','parameters','method','form','seed','action'])
            assert r['parameters']==WIDTHS[c['width']] and r['epochs']==5000 and r['epoch'] in range(10,5001,10)
            assert set(r['graphs'])==set(GRAPHS)
            for j,g in enumerate(GRAPHS,27):
                x=r['graphs'][g]
                assert x['graph_seed']==r['seed']+200000+j and x['starts']==20 and x['seconds']==180
                assert x['steps']>=max(BENCH['iterations']) and set(x['at_step'])==set(map(str,BENCH['iterations']))
                if c['width']==128:
                    assert r['checkpoint_sha256']==c['checkpoint_sha256'] and x['cut']==c['primary_cuts'][g]
        state['completed']=len(runs)
        state['scored_widths']=[r['width'] for r in runs]
        if state['state']=='SUCCEEDED':assert len(runs)==len(cases)
        return state
    except Exception as exc:
        return dict(arm=name,state='OBSERVATION_ERROR',error=repr(exc)[:230])


def refresh():
    with ThreadPoolExecutor(4) as pool:
        states=list(pool.map(worker,range(1,len(PLAN['lanes'])+1)))
    ts=datetime.now(timezone.utc).isoformat(timespec='seconds')
    counts=Counter(s['state'] for s in states)
    complete=Counter(w for s in states for w in s.get('scored_widths',[]))
    gpus={s['gpu'] for s in states if s['state']=='RUNNING' and s.get('gpu')}
    done=counts['SUCCEEDED']==len(states) and complete==Counter({w:12 for w in WIDTHS})
    status=dict(observed_at=ts,counts=counts,verified_running_devices=len(gpus),completed=complete,done=done,lanes=states)
    jobs.atomic_json(REC/'observation.json',status)
    with (REC/'history.jsonl').open('a') as f:
        f.write(json.dumps({k:v for k,v in status.items() if k!='lanes'})+'\n')
    lines=['# MaxCut width pilot on the eight largest GSET graphs','',
           f'YUL201 · {ts} · {counts["RUNNING"]} running · {counts["QUEUED"]+counts["QUEUING"]} queued · {counts["SUCCEEDED"]} succeeded · {counts["OBSERVATION_ERROR"]} observation errors','',
           f'{sum(complete.values())} of 60 models have all eight primary and fixed-iteration scores. Width 128 retains the earlier timed cuts.','',
           '| Width | Parameters | Finished |','|---:|---:|---:|']
    lines.extend(f'| {w} | {n:,} | {complete[w]}/12 |' for w,n in WIDTHS.items())
    lines+=['','| Worker | State | Stage | Width | Epoch or graphs | Finished | Job ID |','|---|---|---|---:|---:|---:|---|']
    for s in states:
        m=s.get('metrics',{})
        lines.append('| '+' | '.join(map(str,[s['arm'],s['state'],s.get('stage',s.get('error','')),
                      m.get('width',''),m.get('epoch',m.get('graphs_scored','')),s.get('completed',''),s.get('job_id','')]))+' |')
    tmp=REC/'STATUS.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(REC/'STATUS.md')
    print(json.dumps({k:v for k,v in status.items() if k!='lanes'}),flush=True)
    for s in states:
        if s['state'] not in ('RUNNING','QUEUED','QUEUING','STARTING','SUCCEEDED'): print(s,flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    with (REC/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if '--scheduled' not in sys.argv or not (REC/'audit_verified.json').exists():
            refresh()

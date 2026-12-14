"""Read-only, receipt-scoped refresh using the project's expmon markers and bounded pulls."""
from dispatch import TOP,WORK,CP,read,observe,lock,sha,jobs,PAPER_HASH,ThreadPoolExecutor
from datetime import datetime,timezone
import sys,time,math
sys.path.insert(0,str(WORK/'new_classes'))
from observe_study import compact

NAMES={'neural':['preflight']+[f'lane{i}' for i in range(1,13)],'cpsat':CP,'validation2':['validation']}
UTC=lambda: datetime.now(timezone.utc).isoformat(timespec='seconds')
DONE={'SUCCEEDED','FAILED','CANCELED','CANCELLED','PREEMPTED','KILLED','STOPPED'}


def registered():
    registry=read(jobs.REG/'profiles'/jobs.PROFILE/'registry.json')['experiments']
    ids={r['job_id']:r for r in registry}
    records=[]
    for stage,lanes in NAMES.items():
        rec=TOP/stage
        p=read(rec/'plan.json')
        assert p['paper_sha256']==PAPER_HASH and p['sha256']==sha(rec/'release.tar.gz')
        for lane in lanes:
            job=read(rec/(lane+'_job.json'))
            uid=job['id']
            meta=ids[uid]
            target=20 if lane.startswith('lane') else 48 if lane=='preflight' else 31 if stage=='validation2' else 1
            assert meta['id']==job['name']==p['campaign']+'_'+lane
            assert meta['source']['release_sha256']==p['sha256'] and p['sha256'] in job['command'][2]
            assert meta['mount']['data']==p['mount']==jobs.MOUNT and meta['run_root']==p['base']+'/'+lane
            assert meta['targets']['arms_completed']==dict(op='==',value=target)
            gpu=int(lane.startswith('lane'))
            assert job['resources'].get('gpu',0)==meta['runtime']['gpu_count']==gpu
            records.append(dict(group=stage,lane=lane,job_id=uid,name=meta['id'],gpu=gpu,goal=target,
                                run_root=meta['run_root'],bundle_sha256=p['sha256']))
    assert len(records)==len({x['job_id'] for x in records})==20
    return records


def check(r):
    rec=TOP/r['group']
    lane=r['lane']
    path=lambda name:rec/(lane+'_'+name+'.json')
    old={}
    if path('observation').exists():
        old=read(path('observation'))
        if old['state']=='SUCCEEDED' and old.get('worker')=='done' and path('results').exists():
            return old
    errors=[]
    if r['gpu'] and old.get('state')=='OBSERVATION_ERROR' and path('results').exists():
        from completion import collect
        try:
            verified=collect(r)
        except (RuntimeError, OSError) as error:
            errors.append(type(error).__name__)
        else:
            if verified is not None:
                info=dict(old,**verified,artifacts_observed_at=UTC())
                jobs.atomic_json(path('observation'),info)
                return info
    for i in range(3):
        try:
            info=observe(rec,lane)
            assert info['job_id']==r['job_id']
            if info['state']=='SUCCEEDED':
                assert info['worker']=='done' and path('results').exists()
                assert read(path('status'))['target_metrics']['arms_completed']['met']
                assert read(path('results'))['job_id']==r['job_id']
            if info['state']=='RUNNING' and info.get('worker') is None:
                raise RuntimeError('marker missing')
            if r['gpu'] and info.get('metrics',{}).get('updates',0)>0 and not path('startup').exists():
                rt=compact(r['run_root'].removeprefix('/mnt/home'),'runtime.json')
                cases=read(rec/'plan.json')['lanes'][int(lane[4:])-1]
                assert rt['job_id']==r['job_id'] and rt['case'] in cases and 'H100' in rt['device']
                assert not rt['smoke'] and rt['steps']==1 and math.isfinite(rt['first_loss']) and rt['first_head_gradient']>0
                jobs.atomic_json(path('startup'),rt)
            if r['gpu'] and info['state']!='SUCCEEDED':
                count=info.get('metrics',{}).get('arms_completed',0)
                prior=len(read(path('summary'))) if path('summary').exists() else 0
                if count>prior or info['state'] in DONE:
                    summary=compact(r['run_root'].removeprefix('/mnt/home'),'summary.json')
                    if summary is not None:
                        assert max(count,prior)<=len(summary)<=20
                        jobs.atomic_json(path('summary'),summary)
                    else:assert count==0
            if errors:info['read_retries']=errors
            return info
        except Exception as e:
            errors.append(type(e).__name__)
            if i<2:time.sleep(2**i)
    info=dict(arm=lane,job_id=r['job_id'],state='OBSERVATION_ERROR',errors=errors,observed_at=UTC())
    jobs.atomic_json(path('observation'),info)
    print(lane,info['state'],errors,flush=True)
    return info


def refresh():
    with lock(TOP,'refresh'):
        if '--scheduled' in sys.argv and (TOP/'monitor_stopped.json').exists():return
        records=registered()
        started=UTC()
        with ThreadPoolExecutor(3) as pool:states=list(pool.map(check,records))
        problems=[]
        for rec,obs in zip(records,states,strict=True):
            rec.update(obs)
            state=obs['state']
            if state=='RUNNING' and obs.get('worker')=='running':
                status=read(TOP/rec['group']/(rec['lane']+'_status.json'))
                now=datetime.now(timezone.utc)
                for field,cap in [('heartbeat_at',180),('metrics_updated_at',1800)]:
                    age=(now-datetime.fromisoformat(status.get(field) or status['started_at'])).total_seconds()
                    rec[field]=status.get(field)
                    if age>cap:problems.append([rec['name'],field+' stale'])
            if state not in {'SUCCEEDED','STARTING','RUNNING','QUEUED','QUEUING'} or obs.get('worker')=='crashed':
                problems.append([rec['name'],state])
        path=TOP/'observation.json'
        previous=read(path) if path.exists() else {}
        stamp=UTC()
        last=previous.get('last_success')
        gap=(datetime.fromisoformat(stamp)-datetime.fromisoformat(last)).total_seconds() if last else None
        if all(r['state']!='OBSERVATION_ERROR' for r in records):last=stamp
        summary=dict(started=started,observed_at=stamp,last_success=last,previous_poll_gap_s=gap,alerts=problems,
                     scheduled='--scheduled' in sys.argv,records=records)
        jobs.atomic_json(path,summary)
        if problems or (gap and gap>900):print('ATTENTION',problems,'seconds since previous good poll',gap,file=sys.stderr)
        from report import publish
        publish(summary)
        if all(r['state'] in DONE or (r.get('evidence')=='remote_status_and_results' and r.get('exit_code')==0) for r in records):
            jobs.atomic_json(TOP/'monitor_stopped.json',dict(timestamp=stamp,alerts=problems))


if __name__=='__main__':
    refresh()

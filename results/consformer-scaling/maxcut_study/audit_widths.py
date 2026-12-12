"""Submit one zero-GPU independent check after every training job is terminal."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from launch_widths import REC,HERE,jobs,PROJECT,read,observe_job,sha
from width_plan import validate
from watch_widths import refresh

AUDIT=REC/'audit'


def canonical(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def prepare():
    refresh()
    observed=read(REC/'observation.json')
    assert observed['done'] and observed['counts']=={'SUCCEEDED':24}
    plan=read(REC/'plan.json')
    validate(read(REC/'source/sweep.json'),'pilot')
    assert sha(REC/'release.tar.gz')==plan['sha256']
    records=[]
    for i,worker in enumerate(observed['lanes'],1):
        name='lane'+str(i)
        job=read(REC/(name+'_job.json'))
        assert worker['arm']==name and worker['job_id']==job['id'] and job['resources']['gpu']==1
        assert plan['sha256'] in ' '.join(job['command'])
        results=read(REC/(name+'_results.json'))
        records.append(dict(id=job['id'],digest=canonical(results)))
    assert len({x['id'] for x in records})==24
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    label='mcwidth_audit_'+stamp
    src=AUDIT/'source'
    src.mkdir()
    for sub in ['expmon','fork']:
        shutil.copytree(REC/'source'/sub,src/sub,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['inputs.json','sweep.json','model.py','width_plan.py','storage_preflight.py','job_environment.sh']:
        shutil.copyfile(REC/'source'/name,src/name)
    shutil.copyfile(HERE/'verify_widths.py',src/'verify_widths.py')
    setup=(REC/'source/setup.sh').read_text().replace('width_worker.py "$1"','verify_widths.py')
    (src/'setup.sh').write_text(setup)
    subprocess.run(['bash','-n','setup.sh'],cwd=src,check=True)
    for p in src.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
    jobs.save_new(src/'audit_input.json',dict(plan=plan,jobs=records,iterations=read(REC/'benchmark_results.json')['iterations']))
    bundle=AUDIT/'release.tar.gz'
    with tarfile.open(bundle,'x:gz') as tar:
        for p in sorted(src.rglob('*')):
            if p.is_file():tar.add(p,arcname=p.relative_to(src))
    base='/mnt/home/generic_consformer/'+label
    jobs.save_new(AUDIT/'plan.json',dict(campaign=label,base=base,profile=jobs.PROFILE,account=jobs.ACCOUNT,
        sha256=sha(bundle),audit_input_sha256=sha(src/'audit_input.json'),parent=plan['campaign']))
    args=['data','push',jobs.MOUNT,str(bundle)+':'+base.removeprefix('/mnt/home')+'/release.tar.gz']
    jobs.save_new(AUDIT/'upload_request.json',dict(profile=jobs.PROFILE,args=args))
    res=jobs.run(args)
    jobs.save_new(AUDIT/'upload.json',dict(code=res.returncode,out=res.stdout,err=res.stderr))
    res.check_returncode()
    jobs.REC,jobs.PLAN=AUDIT,AUDIT/'plan.json'
    jobs.submit('audit',cpu_only=True,target_count=60,project=PROJECT,max_run_seconds=3600)


def check():
    state=observe_job(AUDIT/'audit_job.json',AUDIT,'audit',is_cpu=True)
    jobs.atomic_json(AUDIT/'observation.json',state)
    print(state)
    if state['state']=='SUCCEEDED':
        status=read(AUDIT/'audit_status.json')
        assert status['status']=='done' and status['exit_code']==0 and status['target_metrics']['arms_completed']['met']
        r=read(AUDIT/'audit_results.json')
        assert r['verified'] and r['audit_input_sha256']==sha(AUDIT/'source/audit_input.json')
        assert r['iterations']==read(REC/'benchmark_results.json')['iterations']
        assert r['counts']==dict(arms_completed=60,new_models=48,replayed=12,primary_cuts=480,fixed_cuts=480*len(r['iterations']))
        jobs.atomic_json(REC/'audit_verified.json',dict(job=state,results=r))
        print(r)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    AUDIT.mkdir(exist_ok=True)
    with (AUDIT/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with (REC/'watch.lock').open('a') as monitor:
            fcntl.flock(monitor,fcntl.LOCK_EX)
            if sys.argv[1:]==['submit']:prepare()
            elif sys.argv[1:]==['check']:check()
            else:raise ValueError('Expected submit or check')

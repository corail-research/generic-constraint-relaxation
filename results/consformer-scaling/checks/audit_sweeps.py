"""Prepare and run a single CPU check of two completed EAI experiments."""
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile

WORK=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK/'lights_scaling'))
from launch_scaling import REC as LIGHTS, jobs, submit
from review import observe_job
MAXCUT=WORK/'receipts/maxcut_standard_nll_v1'
AUDIT=WORK/'receipts/lights_v3_maxcut_v1_audit'


def read(p):
    return json.loads(p.read_text())


def canonical(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def spec(root, kind):
    p = read(root/'plan.json')
    assert (p['profile'],p['account']) == (jobs.PROFILE,jobs.ACCOUNT)
    assert hashlib.sha256((root/'release.tar.gz').read_bytes()).hexdigest()==p['sha256']
    if kind=='lights':
        assert read(root/'complete.json')['completed'] == 128
        obs=read(root/'observation.json')['jobs']
        metadata = dict(config=read(root/'source/config.json'))
    else:
        check=read(root/'report_complete.json')
        assert (check['models'], check['graphs']) == (30,1050)
        obs=read(root/'observation.json')['lanes']
        metadata = dict(inputs=read(root/'source/inputs.json'), graphs=read(root/'source/benchmark.json'))
    workers=[]
    for i, cases in enumerate(p['lanes'],1):
        name=f'lane{i}'
        job=read(root/(name+'_job.json'))
        status=read(root/(name+'_status.json'))
        result=read(root/(name+'_results.json'))
        assert job['name']==p['campaign']+'_'+name==status['experiment_id'] and job['id']==status['job_id']
        assert status['status']=='done' and status['exit_code']==0 and status['target_metrics']['arms_completed']['met']
        assert result['verified'] and result['completed']==len(result['runs'])==len(cases)
        assert any(j['arm']==name and j['state']=='SUCCEEDED' and j['job_id']==job['id'] for j in obs)
        workers.append(dict(name=name,id=job['id'],cases=cases,results_digest=canonical(result)))
    assert len(workers)==len(obs)==len(set(v['id'] for v in workers))
    return dict(kind=kind,workers=workers,base=p['base'],campaign=p['campaign'],sha256=p['sha256'],**metadata)


def prepare():
    parents=[spec(MAXCUT,'maxcut'),spec(LIGHTS,'lights')]
    src=AUDIT/'source'
    src.mkdir()
    jobs.atomic_json(src/'parents.json',parents)
    shutil.copytree(LIGHTS/'source/expmon',src/'expmon',ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
    for f in ['job_environment.sh','storage_preflight.py']:
        shutil.copyfile(LIGHTS/'source'/f,src/f)
    setup=(LIGHTS/'source/setup.sh').read_text().replace('--required-free-gib 192','--required-free-gib 1')
    (src/'setup.sh').write_text(setup)
    shutil.copyfile(WORK/'checks/verify_trained_models.py',src/'lane.py')
    subprocess.run(['bash','-n','setup.sh'],cwd=src,check=True)
    for f in src.rglob('*.py'):
        compile(f.read_bytes(),str(f),'exec')
    campaign='verify_lights_maxcut_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    bundle=AUDIT/'release.tar.gz'
    with tarfile.open(bundle,'w:gz') as t:
        for f in sorted(src.rglob('*')):
            if f.is_file():t.add(f,arcname=f.relative_to(src))
    base='/mnt/home/generic_consformer/'+campaign
    jobs.save_new(AUDIT/'plan.json',dict(campaign=campaign,base=base,profile=jobs.PROFILE,account=jobs.ACCOUNT,
        sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),parents_sha256=hashlib.sha256((src/'parents.json').read_bytes()).hexdigest(),
        checkpoints=158,boards=524288,cuts=1050,gpus=0))
    args=['data','push',jobs.MOUNT,str(bundle)+':'+base.removeprefix('/mnt/home')+'/release.tar.gz']
    jobs.save_new(AUDIT/'upload_request.json',dict(profile=jobs.PROFILE,args=args))
    res=jobs.run(args)
    jobs.save_new(AUDIT/'upload.json',dict(code=res.returncode,out=res.stdout,err=res.stderr))
    res.check_returncode()


def main():
    if sys.argv[1:]==['--submit'] and not (AUDIT/'audit_request.json').exists():
        if not (AUDIT/'upload.json').exists():
            prepare()
        submit(AUDIT,'audit',True,158,7200)
    obs=observe_job(AUDIT/'audit_job.json',AUDIT,'audit',is_cpu=True)
    jobs.atomic_json(AUDIT/'observation.json',obs)
    print(obs)
    if obs['state']=='SUCCEEDED':
        result=read(AUDIT/'audit_results.json')
        assert result['verified'] and result['parents_sha256']==read(AUDIT/'plan.json')['parents_sha256']
        assert result['counts']==dict(lights=128,maxcut=30,boards=524288,cuts=1050,arms_completed=158)
        assert obs['worker']=='done' and obs['metrics']['arms_completed']==158
        print(result)


if __name__=='__main__':
    AUDIT.mkdir(exist_ok=True)
    with (AUDIT/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()

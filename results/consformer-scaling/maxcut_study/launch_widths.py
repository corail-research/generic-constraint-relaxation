"""Stage the approved two-seed MaxCut sweep with the project's existing EAI submitter."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from width_plan import PARENT, OUTPUT, ROOT, validate, read, sha

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'final_sudoku')]
import launch_final as jobs
from review import observe_job

FAILED=ROOT/'receipts/maxcut_widths_pilot_v1'
REC=ROOT/'receipts/maxcut_widths_pilot_v2'
jobs.REC,jobs.PLAN=REC,REC/'plan.json'
PROJECT='consformer-maxcut-widths'


def prepare():
    proposal=OUTPUT/'maxcut_pilot_dry_run.json'
    assert sha(proposal)==read(OUTPUT/'maxcut_dry_run_checks.json')['cohorts']['pilot']['sha256']
    spec=read(proposal)
    validate(spec,'pilot')
    original=read(PARENT/'plan.json')
    assert original['account']==jobs.ACCOUNT=='snow.research.er' and original['profile']==jobs.PROFILE=='yul201'
    assert original['fork']==jobs.FORK and original['original']==jobs.ORIGINAL
    completed=read(PARENT/'report_complete.json')
    assert completed['models']==30 and completed['graphs']==1050
    cells={}
    for case in spec['tasks']:
        key=case['seed'],case['method'],case['form']
        cells.setdefault(key,{})[case['width']]=case
    # Keep the two largest widths separate. Medium lanes also replay the midpoint.
    lanes=[]
    for i,cell in enumerate(cells.values()):
        lanes.append([cell[408],cell[40]])
        lanes.append([cell[232],cell[72],cell[128]])
    assert len(lanes)==24 and len({c['task_id'] for group in lanes for c in group})==60
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    campaign='mcwidth_pilot_'+stamp
    plan=dict(campaign=campaign,base='/mnt/home/generic_consformer/'+campaign,account=jobs.ACCOUNT,
              profile=jobs.PROFILE,fork=jobs.FORK,parent_campaign=original['campaign'],original=jobs.ORIGINAL,
              parent_sha256=original['sha256'],sweep_sha256=sha(proposal),seeds=[1479,1480],
              peak_h100=len(lanes),lanes=lanes,epochs=5000,starts=20,seconds=180,
              new_trainings=48,midpoint_replays=12,graphs_per_case=8)
    old=read(FAILED/'preflight_status.json')
    assert old['status']=='crashed' and old['exit_code']==1 and not list(FAILED.glob('lane*_request.json'))
    assert read(FAILED/'plan.json')['sweep_sha256']==plan['sweep_sha256']
    plan.update(repair_attempt=1,repair_of=old['job_id'],repair='Use system bashrc if mounted bashrc is absent on YUL201')
    src=REC/'source'
    shutil.copytree(PARENT/'source',src,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    with tarfile.open(PARENT/'release.tar.gz') as tf:
        for m in tf:
            if m.isfile(): assert tf.extractfile(m).read()==(src/m.name).read_bytes()
    for name in ['worker.py','width_plan.py','width_worker.py']:
        shutil.copyfile(HERE/name,src/name)
    shutil.copyfile(proposal,src/'sweep.json')
    jobs.atomic_json(src/'plan.json',plan)
    setup=(src/'setup.sh').read_text()
    setup=setup.replace('if [[ -r /mnt/home/.bashrc ]]; then tau_source_bashrc /mnt/home/.bashrc; fi',
                        '''if [[ -e /mnt/home/.bashrc ]]; then
    tau_source_bashrc /mnt/home/.bashrc
else
    echo 'No mounted bashrc on YUL201. Using the pinned system bashrc.'
    tau_source_bashrc /etc/bash.bashrc
fi''')
    setup=setup.replace('worker.py "$1"','width_worker.py "$1"').replace('finalsudoku.', 'mcw.')
    assert 'width_worker.py' in setup and 'tau_source_bashrc /mnt/home/.bashrc' in setup
    (src/'setup.sh').write_text(setup)
    subprocess.run(['bash','-n','setup.sh'],cwd=src,check=True)
    for path in src.rglob('*.py'):compile(path.read_bytes(),str(path),'exec')
    bundle=REC/'release.tar.gz'
    with tarfile.open(bundle,'x:gz') as archive:
        for path in sorted(src.rglob('*')):
            if path.is_file():archive.add(path,arcname=path.relative_to(src))
    plan['sha256']=sha(bundle)
    jobs.save_new(jobs.PLAN,plan)
    print(campaign,plan['sha256'],bundle.stat().st_size,'bytes',flush=True)


def submit(lane):
    plan=read(jobs.PLAN)
    assert sha(REC/'release.tar.gz')==plan['sha256']
    if lane=='preflight':
        args=['data','push',jobs.MOUNT,str(REC/'release.tar.gz')+':'+plan['base'].removeprefix('/mnt/home')+'/release.tar.gz']
        jobs.save_new(REC/'upload_request.json',dict(profile=jobs.PROFILE,args=args))
        result=jobs.run(args)
        jobs.save_new(REC/'upload.json',dict(code=result.returncode,out=result.stdout,err=result.stderr))
        result.check_returncode()
        count,cap=5,3600
    elif lane=='benchmark':
        count,cap=2,1800
    else:
        count,cap=len(plan['lanes'][int(lane[4:])-1]),86400
    jobs.submit(lane,cpu_only=lane=='preflight',target_count=count,project=PROJECT,max_run_seconds=cap)


def verify(lane):
    state=observe_job(REC/(lane+'_job.json'),REC,lane,is_cpu=lane=='preflight')
    jobs.atomic_json(REC/(lane+'_observation.json'),state)
    print(json.dumps(state),flush=True)
    if state['state']!='SUCCEEDED':return False
    assert state['worker']=='done'
    status=read(REC/(lane+'_status.json'))
    assert status['exit_code']==0 and status['target_metrics']['arms_completed']['met']
    result=read(REC/(lane+'_results.json'))
    assert result['verified'] and result['completed']==len(result['checks'])
    widths=[40,72,128,232,408] if lane=='preflight' else [40,408]
    assert [x['width'] for x in result['checks']]==widths
    assert all(x['head_grad_norm']>0 and x['parameters']==56*x['width']**2+70*x['width']+7 for x in result['checks'])
    if lane=='preflight':assert result['parents']==12
    else:
        assert 'H100' in read(REC/(lane+'_runtime.json'))['device']
        assert len(result['iterations'])>=2 and all(x['batch']==512 and x['solver_steps_per_second']>0 for x in result['checks'])
    print(json.dumps(result),flush=True)
    return True


def main(mode):
    if mode=='prepare':
        prepare()
    elif mode=='preflight':
        submit('preflight')
    elif mode=='benchmark':
        if not verify('preflight'):raise RuntimeError('CPU preflight not complete')
        submit('benchmark')
    elif mode=='train':
        if not verify('benchmark'):raise RuntimeError('GPU benchmark not complete')
        plan=read(jobs.PLAN)
        lanes=['lane'+str(i) for i in range(1,len(plan['lanes'])+1)]
        missing=[l for l in lanes if not (REC/(l+'_request.json')).exists()]
        if any((REC/(l+'_request.json')).exists() and not (REC/(l+'_job.json')).exists() for l in lanes):
            raise RuntimeError('Resolve prior submission before continuing')
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(submit,missing))
    elif mode in ('check-preflight','check-benchmark'):
        verify(mode[6:])
    else:raise ValueError(mode)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    REC.mkdir(exist_ok=True)
    with (REC/'submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1])

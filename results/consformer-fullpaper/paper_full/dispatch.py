"""Publish a hash-bound stage once. Reuse the existing project submission and monitoring contract."""
import json,hashlib,sys,tarfile,shutil,subprocess,os,fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
WORK=HERE.parent
sys.path[:0]=[str(WORK/'final_sudoku'),str(WORK)]
import launch_final as jobs
from review import observe_job
TOP=WORK/'receipts/paper_full_v1'
PAPER=Path(os.environ.get("PAPER_TEX", "pasted-text-1.txt"))
PAPER_HASH='a3a9edd7e6c40d3e687f748e9e518968c1067eaa6f8f5c81421871d699c30082'
CP=[a+'_'+b for a in ('sudoku','color5','color10') for b in ('id','ood')]


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lock(rec,op='submit'):
    rec.mkdir(parents=True,exist_ok=True)
    file=(rec/(op+'.lock')).open('a')
    fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return file


def prepare(kind,files,entry,details):
    assert __debug__ and sha(PAPER)==PAPER_HASH
    rec=TOP/kind
    assert not (rec/'plan.json').exists()
    src=rec/'source'
    src.mkdir()
    parents=[]
    for prior in ('sudoku_satnet_select_5x6','neglog_sudoku_gc_v1','maxcut_data_env_v1'):
        old=WORK/'receipts'/prior
        bundle=old/'release.tar.gz'
        assert read(old/'plan.json')['sha256']==sha(bundle)
        parents.append(sha(bundle))
        with tarfile.open(bundle) as tar:
            if prior=='sudoku_satnet_select_5x6':
                for m in tar:
                    if m.isfile() and (m.name.split('/')[0] in ('expmon','fork','official') or m.name in ('revision.json','data.json')):
                        tar.extract(m,src,filter='data')
            else:
                names=['inputs.json','data.py','compiled.py','compile_meta.json'] if prior.startswith('neglog') else ['job_environment.sh','storage_preflight.py','setup.sh']
                for name in names:tar.extract(name,src,filter='data')
    for f in files:shutil.copyfile(HERE/f,src/Path(f).name)
    setup=src/'setup.sh'
    text=setup.read_text().replace('env_check.py',entry).replace('PYTHONPATH="$PWD:', 'PYTHONPATH="$PWD:$PWD/fork:$PWD/official:')
    assert entry in text and 'tau_source_bashrc /mnt/home/.bashrc' in text
    setup.write_text(text)
    name='fullpaper_'+kind+'_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    plan=dict(campaign=name,base='/mnt/home/generic_consformer/'+name,profile=jobs.PROFILE,account=jobs.ACCOUNT,
        mount=jobs.MOUNT,image=jobs.IMAGE,source=read(src/'revision.json'),paper_sha256=PAPER_HASH,parents=parents,**details)
    jobs.save_new(src/'campaign.json',plan)
    subprocess.run(['bash','-n',str(setup)],check=True)
    for f in src.rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
    bundle=rec/'release.tar.gz'
    with tarfile.open(bundle,'x:gz') as tar:
        for f in sorted(src.rglob('*')):
            if f.is_file():tar.add(f,arcname=f.relative_to(src))
    plan.update(sha256=sha(bundle))
    jobs.save_new(rec/'plan.json',plan)
    return plan


def upload(rec):
    plan=read(rec/'plan.json')
    assert sha(rec/'release.tar.gz')==plan['sha256']
    args=['data','push',jobs.MOUNT,str(rec/'release.tar.gz')+':'+plan['base'].removeprefix('/mnt/home')+'/release.tar.gz']
    jobs.save_new(rec/'upload_request.json',dict(profile=jobs.PROFILE,args=args))
    res=jobs.run(args)
    jobs.save_new(rec/'upload.json',dict(code=res.returncode,out=res.stdout,err=res.stderr))
    res.check_returncode()


def submit(rec,lane,count,seconds,cpu=False):
    jobs.REC=rec
    jobs.PLAN=rec/'plan.json'
    assert not (rec/(lane+'_request.json')).exists()
    jobs.submit(lane,cpu_only=cpu,target_count=count,project='consformer-full-reproduction',
                cpu_cores=6,max_run_seconds=seconds)


def observe(rec,lane):
    info=observe_job(rec/(lane+'_job.json'),rec,lane,is_cpu=True)
    jobs.atomic_json(rec/(lane+'_observation.json'),info)
    print(lane,info['state'],info.get('worker'),info.get('stage'),info.get('metrics'),flush=True)
    return info


def poll(rec):
    with lock(rec,'observe'):
        lanes=[f.name[:-9] for f in sorted(rec.glob('*_job.json'))]
        with ThreadPoolExecutor(4) as p:return list(p.map(lambda l:observe(rec,l),lanes))


if __name__=='__main__':
    kind,operation=sys.argv[1:3]
    rec=TOP/kind
    if operation=='poll':poll(rec)
    elif kind=='cpsat' and operation=='launch':
        with lock(rec):
            prepare(kind,['baseline.py'],'baseline.py',dict(tasks=CP,workers=6,budget_s=10))
            upload(rec)
            with ThreadPoolExecutor(3) as p:list(p.map(lambda l:submit(rec,l,1,21600,True),CP))
    else:raise ValueError(operation)

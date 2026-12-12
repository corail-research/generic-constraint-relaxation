"""Build separate immutable data and experiment releases using the existing EAI submitter."""
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
sys.path[:0]=[str(WORK),str(WORK/'final_sudoku')]
import launch_final as jobs

UPSTREAM=WORK.parent/'consformer-repro/upstream'
PRIOR=WORK/'receipts/neglog_sudoku_gc_v1/source'
DATA_REC=WORK/'receipts/maxcut_paper_inputs_v1'
RUN_REC=WORK/'receipts/maxcut_standard_nll_v1'


def benchmark():
    raw=jobs.git(UPSTREAM,'show',jobs.ORIGINAL+':analysis.py')
    entry=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='run_analysis_CUT_GSET')
    values={n.targets[0].id:ast.literal_eval(n.value) for n in entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id.startswith('GSET')}
    result={g:dict(group=group,bks=values['GSETSBEST'][g]) for group in ['GSETS_800','GSETS_1k','GSETS_2k','GSETS_3k'] for g in values[group]}
    assert set(result)==set(values['GSETS']) and len(result)==35
    return result


def prepare(rec,training):
    rec.mkdir(exist_ok=False)
    src=rec/'source';src.mkdir()
    for n in ['expmon','job_environment.sh','storage_preflight.py']:
        f=PRIOR/n
        if f.is_dir(): shutil.copytree(f,src/n,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        else:shutil.copyfile(f,src/n)
    jobs.atomic_json(src/'benchmark.json',benchmark())
    setup=(WORK/'final_sudoku/setup.sh').read_text().replace('"$py" lane.py "$1"','"$py" '+('worker.py "$1"' if training else 'prepare_inputs.py'))
    (src/'setup.sh').write_text(setup)
    shutil.copyfile(HERE/'prepare_inputs.py',src/'prepare_inputs.py')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    campaign=('maxcut_losses_' if training else 'maxcut_inputs_')+stamp
    base='/mnt/home/generic_consformer/'+campaign
    plan=dict(campaign=campaign,base=base,original=jobs.ORIGINAL,profile=jobs.PROFILE,account=jobs.ACCOUNT)
    if training:
        shutil.copytree(PRIOR/'fork',src/'fork',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for n in ['worker.py','model.py','objectives.py']:shutil.copyfile(HERE/n,src/n)
        data=json.loads((DATA_REC/'plan.json').read_text())
        meta=json.loads((DATA_REC/'preflight_results.json').read_text())
        jobs.atomic_json(src/'inputs.json',dict(folder=data['base']+'/preflight/data',**meta))
        arms=[(m,form,seed) for seed in range(1479,1484) for m in ['product','godel','lukasiewicz'] for form in ['standard','nll']]
        plan.update(fork=jobs.FORK,lanes=[arms[i::8] for i in range(8)],seeds=list(range(1479,1484)),epochs=5000,starts=20,seconds=180,peak_h100=8)
        jobs.atomic_json(src/'plan.json',plan)
    subprocess.run(['bash','-n','setup.sh'],cwd=src,check=True)
    for f in src.rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
    bundle=rec/'release.tar.gz'
    with tarfile.open(bundle,'w:gz') as tar:
        for p in sorted(src.rglob('*')):
            if p.is_file():tar.add(p,arcname=p.relative_to(src))
    plan['sha256']=hashlib.sha256(bundle.read_bytes()).hexdigest()
    jobs.save_new(rec/'plan.json',plan)
    res=jobs.run(['data','push',jobs.MOUNT,str(bundle)+':'+base.removeprefix('/mnt/home')+'/release.tar.gz'])
    jobs.save_new(rec/'upload.json',dict(code=res.returncode,out=res.stdout,err=res.stderr))
    res.check_returncode()

if __name__=='__main__':
    mode=sys.argv[1];rec=DATA_REC if mode=='inputs' else RUN_REC
    jobs.REC,jobs.PLAN=rec,rec/'plan.json'
    if mode in ('inputs','pilot'):
        prepare(rec,mode=='pilot')
        jobs.submit('preflight',cpu_only=True,target_count=1,project='consformer-maxcut',max_run_seconds=7200)
    elif mode=='submit':
        assert json.loads((rec/'preflight_results.json').read_text())['verified']
        lanes=json.loads(jobs.PLAN.read_text())['lanes']
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda i:jobs.submit(f'lane{i}',cpu_only=False,target_count=len(lanes[i-1]),project='consformer-maxcut',max_run_seconds=345600),map(int,sys.argv[2:])))

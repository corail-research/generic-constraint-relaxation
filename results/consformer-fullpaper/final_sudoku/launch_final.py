"""Freeze the two upstream trees and submit eight independent single-H100 workers."""
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
sys.path.insert(0,str(WORK))
from launch import ACCOUNT, IMAGE, MOUNT, PROFILE, REG, atomic_json, run, save_new

FORK="f3a9a09f93127cec84e688b8a572641126bd6ff2"
ORIGINAL="1479d0e1c01666d5ed395e0071a367aca536788c"
ARMS=("dedicated","godel","lukasiewicz","product","product_neglog","original")
REC=WORK/"receipts"/os.environ.get("FINAL_SUDOKU_RECEIPT","sudoku_satnet_select_5x6")
PLAN=REC/"plan.json"


def git(repo,*args):
    env=os.environ.copy()
    for variable in ("GITHUB_TOKEN","GH_TOKEN"):env.pop(variable,None)
    return subprocess.check_output(["git","-C",str(repo),"-c","credential.helper=","-c","credential.helper=!gh auth git-credential",*args],env=env)


def prepare():
    REC.mkdir(exist_ok=False)
    src=REC/"source"
    src.mkdir()
    changes=[]
    for repo,rev,top,prefix in [(WORK/"source",FORK,"cpmpy/cpmpy/","fork/cpmpy"),
                                (WORK.parent/"consformer-repro/upstream",ORIGINAL,"","official")]:
        tree=git(repo,"ls-tree","-r",rev,"--",top or ".").decode().splitlines()
        for entry in tree:
            meta,rel=entry.split("\t",1)
            if not rel.endswith(".py"):continue
            if not top and not (rel.startswith("consformer/") or rel in ("analysis.py","main_sudoku.py")):continue
            blob=meta.split()[-1]
            local=repo/rel
            data=local.read_bytes() if local.is_file() else b""
            if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=blob:
                data=git(repo,"cat-file","blob",blob)
            assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==blob
            dest=src/prefix/rel.removeprefix(top)
            dest.parent.mkdir(parents=True,exist_ok=True)
            text=data.decode()
            if top and dest.name in {"main.py","wandbpub.py","consformer.py"}:
                patched="".join(re.sub(r'\["([a-z_]+)"\]',r"['\1']",l) if 'f"' in l and
                                ('hyperparams["' in l or 'params["scheduler"]' in l) else l for l in text.splitlines(keepends=True))
                if patched!=text:
                    assert ast.dump(ast.parse(text))==ast.dump(ast.parse(patched))
                    changes.append(rel); text=patched
            dest.write_bytes(text.encode())
    # Match the released baseline's checkpoint opportunities (10, 20, ..., 5000).
    trainer = src / "fork/cpmpy/consformer/model/trainer.py"
    old = "epoch % self.log_interval == 0 or epoch == 1 or epoch == self.num_epochs"
    source = trainer.read_text()
    assert source.count(old) == 1
    trainer.write_text(source.replace(old, "epoch % self.log_interval == 0 or epoch == self.num_epochs"))
    for n in ("setup.sh","worker.py","lane.py"):
        shutil.copyfile(HERE/n,src/n)
    for n in ("job_environment.sh","storage_preflight.py"):
        shutil.copyfile(WORK.parent/"consformer-repro/release"/n,src/n)
    shutil.copyfile(WORK/"campaign/data.json",src/"data.json")
    shutil.copytree(REG/"expmon",src/"expmon",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    tree=ast.parse((src/"fork/cpmpy/consformer/main.py").read_text())
    vals={x.targets[0].id:ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
          and isinstance(x.targets[0],ast.Name) and x.targets[0].id in ("PROBLEMS","HYPERPARAMS","BASE_FOLDERS")}
    hp=vals["HYPERPARAMS"]
    assert vals["BASE_FOLDERS"]==["../_results/sudoku_version_1"]
    assert vals["PROBLEMS"]==[("sudoku","sudoku-ood")]+[("sudoku-neq","sudoku-ood")]*4
    assert [(h["loss_dim"],h["use_nested_loss_dim"],h["log_loss"]) for h in hp]==[(1,False,False),(0,True,False),(1,True,False),(2,True,False),(2,True,True)]
    assert all(h["epochs"]==5000 and h["subset_threshold"]==.5 and h["batch_size"]==512 for h in hp)
    lanes=[[] for _ in range(8)]
    for i,pair in enumerate((arm,rep) for rep in range(1,6) for arm in ARMS):
        lanes[i%8].append(pair)
    assert sum(map(len,lanes))==len({tuple(v) for lane in lanes for v in lane})==30
    atomic_json(src/"revision.json",dict(fork=FORK,original=ORIGINAL,fstring_syntax_only=changes, fork_checkpoint_interval=10, fork_first_checkpoint_epoch=10))
    atomic_json(src/"lanes.json",lanes);atomic_json(src/"settings.json",hp)
    py311=Path.home()/".local/share/uv/python/cpython-3.11-macos-aarch64-none/bin/python3"
    subprocess.run([py311,"-c","import pathlib; [compile(p.read_bytes(),str(p),'exec') for p in pathlib.Path('.').rglob('*.py')]"],cwd=src,check=True)
    subprocess.run(["bash","-n",str(src/"setup.sh")],check=True)
    release=REC/"release.tar.gz"
    with tarfile.open(release,"w:gz") as tar:
        for f in sorted(src.rglob("*")):
            if f.is_file():tar.add(f,arcname=f.relative_to(src))
    sha=hashlib.sha256(release.read_bytes()).hexdigest()
    campaign="sudoku_satnet_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base="/mnt/home/generic_consformer/"+campaign
    save_new(PLAN,dict(campaign=campaign,base=base,sha256=sha,lanes=lanes,fork=FORK,original=ORIGINAL,
                       profile=PROFILE,account=ACCOUNT,gpus=8,seeds=[1479,1480,1481,1482,1483],epoch_budget=5000,solve_steps=2000,
                       training="9000 SATNet (39_50 train)", checkpoint_selection="1000 SATNet (39_50 test)",
                       rule="minimum method-specific loss at 10 solving iterations every 10 epochs",
                       final_evaluation="18000 RRN (47_64 test), staged only after locking the selected checkpoint",
                       warm_start=False))
    res=run(["data","push",MOUNT,str(release)+":"+base.removeprefix("/mnt/home")+"/release.tar.gz"])
    save_new(REC/"upload.json",dict(code=res.returncode,out=res.stdout,err=res.stderr));res.check_returncode()


def submit(lane, *, cpu_only=None, target_count=None, project="final-sudoku", max_run_seconds=None, cpu_cores=3, gpu_model="H100"):
    plan=json.loads(PLAN.read_text())
    assert json.loads((REC/"upload.json").read_text())["code"]==0
    assert hashlib.sha256((REC/"release.tar.gz").read_bytes()).hexdigest()==plan["sha256"]
    smoke=lane=="preflight" if cpu_only is None else cpu_only
    count=target_count if target_count is not None else (6 if smoke else len(plan["lanes"][int(lane.removeprefix("lane"))-1]))
    targets={"arms_completed":{"op":"==","value":count}}
    root=plan["base"]+"/"+lane
    name=plan["campaign"]+"_"+lane
    boot=f"""import os, sys, json, hashlib, pathlib, tarfile
r=pathlib.Path({root!r});r.mkdir(exist_ok=False)
s=r/'source';s.mkdir()
release=r.parent/'release.tar.gz'
assert hashlib.sha256(release.read_bytes()).hexdigest()=={plan['sha256']!r}
with tarfile.open(release) as tar:tar.extractall(s)
(r/'targets.json').write_text(json.dumps({targets!r}))
os.environ.update(PYTHONPATH=str(s), PYTHONUNBUFFERED='1')
os.execv(sys.executable,[sys.executable,'-m','expmon','run','--root',str(r),'--id',{name!r},'--targets',str(r/'targets.json'),'--','bash',str(s/'setup.sh'),{lane!r}])
"""
    resources=["--cpu",str(cpu_cores),"--mem","12"] if smoke else ["--gpu","1","--gpu-model-filter",gpu_model,"--cpu","6","--mem","80"]
    args=["job","submit","--account",ACCOUNT,"--name",name,"--preemptable","--priority","low","--bid","10",*resources,
          "--max-run-time",str(max_run_seconds or (1800 if smoke else 172800)),"--image",IMAGE,"--data",MOUNT+":/mnt/home:rw",
          "--env","EXPERIMENT_RUN_ROOT="+root,"--format","json","--","/opt/conda/bin/python","-c",boot]
    save_new(REC/(lane+"_request.json"),dict(profile=PROFILE,args=args))
    res=run(args)
    save_new(REC/(lane+"_response.json"),dict(code=res.returncode,out=res.stdout,err=res.stderr))
    res.check_returncode()
    job=json.loads(res.stdout);save_new(REC/(lane+"_job.json"),job)
    registry=REG/"profiles"/PROFILE/"registry.json"
    with registry.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        reg=json.loads(registry.read_text())
        reg["experiments"].append(dict(id=name,job_id=job["id"],project=project,adapter="markers",run_root=root,
            mount=dict(data=MOUNT,path="/mnt/home"),targets=targets,artifacts=["status.json","results.json"],
            completion_artifacts=["results.json"],runtime=dict(image=IMAGE,gpu_count=int(not smoke)),
            source=dict(release_sha256=plan["sha256"],local_release=str(REC/"release.tar.gz"))))
        atomic_json(registry,reg)
    print(lane,job["id"],job["state"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare();submit("preflight")
    elif sys.argv[1]=="train":
        assert json.loads((REC/"preflight_verified.json").read_text())["completed"]==6
        with ThreadPoolExecutor(4) as pool:list(pool.map(submit,[f"lane{i}" for i in range(1,9)]))

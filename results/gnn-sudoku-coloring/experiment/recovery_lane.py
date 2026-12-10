"""Complete unfinished lane members, preserving prior attempts and pinning the selected artifact."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from data import digest
from expmon.reporter import atomic_json, report_metrics

source=Path(__file__).resolve().parent
root=Path(os.environ["EXPERIMENT_RUN_ROOT"])
base=root.parent
torch.set_num_threads(1)

def run_child(script,args,log):
    with log.open("x") as out:
        proc=subprocess.run([sys.executable,str(source/script),*map(str,args)],stdout=out,stderr=subprocess.STDOUT)
    if proc.returncode:
        print(log.read_text()[-3000:],flush=True)
        raise RuntimeError(f"{script} {args[0]} exited with status {proc.returncode}")

def verify_resume():
    runs=0
    for t,m in [("sudoku","product"),("sudoku16","godel"),("color5","specific"),("color10","product_neglog")]:
        d=root/t;d.mkdir()
        args=[t,m,1479]
        run_child("worker.py",[*args,d/"reference",base,"--smoke"],d/"original.log")
        run_child("recoverable_worker.py",[*args,d/"interrupted",base,"--smoke","--checkpoint-dir",d/"state","--stop-after",1],d/"interrupted.log")
        run_child("recoverable_worker.py",[*args,d/"resumed",base,"--smoke","--checkpoint-dir",d/"state"],d/"resumed.log")
        a,b=[json.loads((d/k/"result.json").read_text()) for k in ("reference","resumed")]
        assert b["resumed_after_epoch"]==1
        for key in ("scores","updates","initial_sha256","selection"):assert a[key]==b[key],key
        ref,actual=[torch.load(d/k/"best.pt",map_location="cpu",weights_only=True) for k in ("reference","resumed")]
        assert ref.keys()==actual.keys() and all(torch.equal(ref[k],actual[k]) for k in ref)
        runs+=1;report_metrics(dict(arms_completed=runs),stage="verified_resume_"+t)
    atomic_json(root/"results.json",dict(completed=runs))

def train(lane):
    plan=json.loads((source/"lanes.json").read_text())[lane-1]
    finished=[]
    for t,m,s in plan:
        key=f"{t}_{m}_{s}"
        dest=base/"runs"/key
        state=base/"recovery_state"/key
        state.mkdir(parents=True,exist_ok=True)
        with (state/"writer.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (dest/"result.json").exists():
                folder=root/"runs"/key
                report_metrics(dict(arms_completed=len(finished),seed=s),stage="setup_"+key)
                run_child("recoverable_worker.py",[t,m,s,folder,base,"--checkpoint-dir",state],root/(key+".log"))
                completed=json.loads((folder/"result.json").read_text())
                assert digest(folder/"best.pt")==completed["selection"]["checkpoint_sha256"]
                if dest.exists():
                    archival=base/"preemption_archive"/key
                    archival.parent.mkdir(exist_ok=True)
                    assert not dest.is_symlink() and not archival.exists() and not (dest/"result.json").exists()
                    dest.rename(archival)
                dest.symlink_to(folder,target_is_directory=True)
            result=json.loads((dest/"result.json").read_text())
            assert (result["task"],result["method"],result["seed"])==(t,m,s) and not result["smoke"]
            assert digest(dest/"best.pt")==result["selection"]["checkpoint_sha256"]
            finished.append(result)
            atomic_json(root/"results.json",dict(completed=len(finished),arms=finished))
            report_metrics(dict(arms_completed=len(finished),seed=s),stage="complete_"+key)

if __name__=="__main__":
    if sys.argv[1]=="preflight":verify_resume()
    else:train(int(sys.argv[1]))

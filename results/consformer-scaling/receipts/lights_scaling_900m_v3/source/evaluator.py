"""Deterministic, resumable evaluation of frozen checkpoints; each lane owns a task and seed."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from expmon.reporter import atomic_json,report_metrics
from problems import METHODS,Problem,fingerprint
from pilot import network,advance,digest
from cohorts import NAMES,build

HERE=Path(__file__).resolve().parent
CUTS=(1,16,64,256,512,1024,2048)
BATCH=32

def problem_for(name):
    return Problem("queens" if name=="queens10" else "lights",int(name.removeprefix("queens").removeprefix("lights")))

def load_locked(net,row):
    path=Path(row["checkpoint"])
    locked=json.loads((path.parent/"selection_lock.json").read_text())
    trace=json.loads((path.parent/"validation.json").read_text())
    assert locked==row["selection"] and min(trace,key=lambda item:item[1])==[locked["update"],locked["loss"]]
    assert digest(path)==locked["checkpoint_sha256"]
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    net.eval()

def verify_witness(problem,obs,choices):
    if problem.task=="queens":
        return all((obs[i]<0 or c==obs[i]) for i,c in enumerate(choices)) and all(
            a!=b and abs(a-b)!=j-i for i,a in enumerate(choices) for j,b in enumerate(choices) if j>i)
    n=problem.n
    grid=np.asarray(choices,dtype=np.uint8).reshape(n,n)
    for r,c in np.ndindex(n,n):
        neighbors=((r,c),(r-1,c),(r+1,c),(r,c-1),(r,c+1))
        value=sum(int(grid[a,b]) for a,b in neighbors if 0<=a<n and 0<=b<n)%2
        if value!=obs[r*n+c]:return False
    return True

@torch.inference_mode()
def replay(net,problem,boards,rng,budget,random_control,report=None):
    torch.manual_seed(rng)
    state,free=problem.start(boards)
    best=torch.full((len(boards),),10**6)
    first=torch.full_like(best,budget+1)
    width=problem.n if problem.task=="queens" else problem.n**2
    witness=torch.full((len(boards),width),-1)
    for step in range(1,budget+1):
        if random_control:
            digits=torch.randint(problem.k,free.shape)
            state=torch.where(free[:,:,None],F.one_hot(digits,problem.k).float(),state)
        else:
            state=advance(net,problem,state,free)
        viol=problem.violations(state,boards)
        hit=(viol==0)&(first>step)
        if hit.any():witness[hit]=state.argmax(-1)[hit,:width]
        first=torch.where(hit,step,first)
        best=torch.minimum(best,viol)
        if report and step in (1,256,1024):report(step)
        if (first<=step).all():break
    for i in torch.nonzero(first<=budget).flatten().tolist():
        assert verify_witness(problem,boards[i].tolist(),witness[i].tolist())
    assert torch.equal(best==0,first<=budget)
    return dict(first=first.tolist(),best=best.tolist(),witness=witness.tolist())

def run_one(name,method,seed,boards,problem,net,root,meta,selected,smoke=False):
    budget=8 if smoke else CUTS[-1]
    out=root/(name+"_"+method)
    out.mkdir(exist_ok=True)
    first=[];viol=[];hashes=[]
    for ix,block in enumerate(boards.split(BATCH)):
        rng=7651031+seed*1000+100000*NAMES.index(name)+ix
        path=out/f"block_{ix:04d}.json"
        binding=dict(input_sha256=fingerprint(block.numpy()),checkpoint_sha256=selected,seed=seed,
                     rng=rng,budget=budget,cohort=name,method=method,offset=len(first))
        if path.exists():
            evidence=json.loads(path.read_text())
            assert evidence["binding"]==binding
        else:
            def heartbeat(step):
                report_metrics(dict(seed=seed,completed_boards=len(first),batch=ix,refinement=step),
                               stage=f"evaluating_{name}_{method}")
            result=replay(net,problem,block,rng,budget,method=="random",heartbeat if ix==0 else None)
            evidence=dict(binding=binding,**result)
            atomic_json(path,evidence)
        assert len(evidence["first"])==len(block) and len(evidence["best"])==len(block)
        first.extend(evidence["first"]);viol.extend(evidence["best"]);hashes.append(digest(path))
        if ix==0 or (ix+1)%8==0:
            report_metrics(dict(seed=seed,completed_boards=len(first),solved=sum(v<=budget for v in first)),
                           stage=f"evaluating_{name}_{method}")
    cuts=[c for c in CUTS if c<=budget]
    if budget not in cuts:cuts.append(budget)
    a=np.asarray(first);v=np.asarray(viol)
    assert np.all((a>=1)&(a<=budget+1)) and np.array_equal(v==0,a<=budget)
    row=dict(cohort=name,method=method,seed=seed,budget=budget,total=len(a),solved=int((a<=budget).sum()),
             by_step={str(k):int((a<=k).sum()) for k in cuts},mean_best_violations=float(v.mean()),
             input_sha256=meta["input_sha256"],checkpoint_sha256=selected,smoke=smoke,
             block_manifest_sha256=hashlib.sha256("".join(hashes).encode()).hexdigest())
    if name=="queens10":
        counts=(boards>=0).sum(1).numpy()
        row["by_clues"]={str(k):dict(total=int((counts==k).sum()),solved=int(((a<=budget)&(counts==k)).sum())) for k in (4,5,6)}
    atomic_json(out/"result.json",row)
    return row

def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    name=sys.argv[1]
    root=Path(os.environ["EXPERIMENT_RUN_ROOT"])
    prep=name=="preflight"
    sets=root.parent/"inputs"
    if prep:meta=build(sets)
    else:meta=json.loads((sets/"manifest.json").read_text())
    manifest=json.loads((HERE/"checkpoints.json").read_text())
    lookup={(r["task"],r["method"],r["seed"]):r for r in manifest}
    if prep:
        # Hash every original weight before any production lane starts.
        for row in manifest:assert digest(Path(row["checkpoint"]))==row["selection"]["checkpoint_sha256"]
    seed=1479 if prep else int(name.split("_")[1])
    cohorts=NAMES if prep else [name.split("_")[0]]
    done=[]
    for cohort in cohorts:
        p=problem_for(cohort)
        boards=torch.from_numpy(np.load(sets/(cohort+".npy"),allow_pickle=False))
        assert fingerprint(boards.numpy())==meta[cohort]["input_sha256"]
        if prep:boards=boards[:8]
        net=network(p)
        for method in (*METHODS,"random"):
            row=lookup.get((p.task,method,seed))
            if row:load_locked(net,row)
            ck=row["selection"]["checkpoint_sha256"] if row else None
            result=run_one(cohort,method,seed,boards,p,net,root,meta[cohort],ck,prep)
            done.append(result)
            atomic_json(root/"results.json",dict(arms=done,completed=len(done)))
            report_metrics(dict(arms_completed=len(done),seed=seed,solved=result["solved"]),
                           stage=f"scored_{cohort}_{method}")
    if prep:atomic_json(root/"cohorts.json",meta)

if __name__=="__main__":
    main()

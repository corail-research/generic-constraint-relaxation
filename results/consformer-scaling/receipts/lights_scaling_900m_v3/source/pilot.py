"""Matched unsupervised ConsFormer training and exact discrete scoring for two new CSP families."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from problems import COUNTS,METHODS,Problem,fingerprint,make_split
from cpmpy.consformer.model.solvers import ConsFormer
from expmon.reporter import atomic_json,report_metrics

HERE=Path(__file__).resolve().parent
SEEDS=range(1479,1484)
STEPS=1024
EVAL_STEPS=256
REFINEMENTS=5


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def network(problem):
    return ConsFormer(input_size=problem.k,embedding_size=48,hidden_size=48,num_heads=2,expand_size=96,
                      output_size=problem.k,num_layers=2,vocab_size=problem.k,drop_out=.1,subset_threshold=.5,
                      ape_dim=1,rpe="mask",tau=.1)


def weight_hash(net):
    result=hashlib.sha256()
    for name,tensor in sorted(net.state_dict().items()):
        result.update(name.encode()+b"\0")
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def advance(net,problem,state,free):
    return net(state,problem.graph.expand(len(state),-1,-1),free)[0]


@torch.no_grad()
def validate(net,problem,boards,method,seed):
    net.eval()
    total=0.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(385107+seed)
        for obs in boards.split(32):
            state,free=problem.start(obs)
            for _ in range(REFINEMENTS):
                state=advance(net,problem,state,free)
            total+=float(problem.loss(state,method))*len(obs)
    return total/len(boards)


@torch.inference_mode()
def evaluate(net,problem,boards,seed,budget,random_control=False):
    net.eval()
    first_steps=[]
    fewest=[]
    checkpoints=sorted(set(v for v in (1,16,64,budget) if v<=budget))
    curves={k:0 for k in checkpoints}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+950000)
        for obs in boards.split(32):
            state,free=problem.start(obs)
            first=torch.full((len(obs),),budget+1)
            best=torch.full_like(first,10000)
            for step in range(1,budget+1):
                if random_control:
                    state=torch.where(free[:,:,None],F.one_hot(torch.randint(problem.k,free.shape),problem.k).float(),state)
                else:
                    state=advance(net,problem,state,free)
                violations=problem.violations(state,obs)
                first=torch.where((violations==0)&(first>step),step,first)
                best=torch.minimum(best,violations)
            for cutoff in checkpoints:curves[cutoff]+=int((first<=cutoff).sum())
            first_steps.extend(first.tolist());fewest.extend(best.tolist())
    assert curves[budget]==sum(n==0 for n in fewest)
    return dict(solved=curves[budget],total=len(boards),by_step=curves,mean_best_violations=float(np.mean(fewest)),
                fewest_violations=fewest,first_solve_step=first_steps)


def run_arm(problem,method,seed,folder,train,valid,trials,smoke=False):
    folder.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    net=network(problem)
    initial=weight_hash(net)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
    sampler=torch.Generator().manual_seed(seed+6710)
    trace=[]
    best=float("inf")
    updates=4 if smoke else STEPS
    every=2 if smoke else 64
    batch_size=8 if smoke else 32
    selected=folder/"best.pt"
    for step in range(1,updates+1):
        net.train()
        indices=torch.randint(len(train),(batch_size,),generator=sampler)
        obs=train[indices]
        state,free=problem.start(obs)
        pred=advance(net,problem,state,free)
        loss=problem.loss(pred,method)
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step==1 or step%every==0:
            report_metrics(dict(update=step,seed=seed,training_loss=float(loss.detach()),gradient_norm=float(norm)),stage=f"train_{problem.task}_{method}")
        if step%every==0:
            score=validate(net,problem,valid,method,seed)
            assert np.isfinite(score)
            trace.append([step,score])
            if score<best:
                best=score
                torch.save(net.state_dict(),folder/"new.pt")
                (folder/"new.pt").replace(selected)
            atomic_json(folder/"validation.json",trace)
    selection=dict(update=min(trace,key=lambda row:row[1])[0],loss=best,
                   validation_sha256=fingerprint(valid.numpy()),checkpoint_sha256=digest(selected))
    atomic_json(folder/"selection_lock.json",selection)
    net.load_state_dict(torch.load(selected,map_location="cpu",weights_only=True),strict=True)
    assert digest(selected)==selection["checkpoint_sha256"]
    test,_,_=make_split(problem.task,"test",16 if smoke else None)
    budget=4 if smoke else EVAL_STEPS
    scores=evaluate(net,problem,test,seed,budget)
    if not trials:
        trials.update(evaluate(net,problem,test,seed,budget,random_control=True))
    atomic_json(folder/"outcomes.json",scores)
    row=dict(task=problem.task,method=method,seed=seed,smoke=smoke,updates=updates,batch_size=batch_size,
             training_sha256=fingerprint(train.numpy()),test_sha256=fingerprint(test.numpy()),
             initial_weights_sha256=initial,selection=selection,validation_checks=len(trace),
             budget=budget,solved=scores["solved"],total=len(test),by_step=scores["by_step"],
             mean_best_violations=scores["mean_best_violations"],
             random_solved=trials["solved"],random_mean_best_violations=trials["mean_best_violations"],
             outcomes_sha256=digest(folder/"outcomes.json"),checkpoint=str(selected),torch_version=torch.__version__)
    atomic_json(folder/"result.json",row)
    return row


def main():
    torch.set_num_threads(2)
    root=Path(os.environ["EXPERIMENT_RUN_ROOT"])
    name=sys.argv[1]
    smoke=name=="preflight"
    if smoke:
        from audit import audit
        data_audit=[audit(task) for task in ("queens","lights")]
        atomic_json(root/"audit.json",data_audit)
    else:
        data_audit=json.loads((root.parent/"preflight"/"audit.json").read_text())
    done=[]
    for task in ("queens","lights"):
        if not smoke and not name.startswith(task+"_"):continue
        seed=1479 if smoke else int(name.split("_")[-1])
        assert seed in SEEDS
        problem=Problem(task)
        train=make_split(task,"train",32 if smoke else None)[0]
        valid=make_split(task,"validation",16 if smoke else None)[0]
        audit_row=next(r for r in data_audit if r["task"]==task)
        if not smoke:
            assert fingerprint(train.numpy())==audit_row["data"]["train"]["input_sha256"]
            assert fingerprint(valid.numpy())==audit_row["data"]["validation"]["input_sha256"]
        control={}
        for method in METHODS:
            row=run_arm(problem,method,seed,root/f"{task}_{method}",train,valid,control,smoke)
            if not smoke:assert row["test_sha256"]==audit_row["data"]["test"]["input_sha256"]
            assert all(r["initial_weights_sha256"]==row["initial_weights_sha256"] for r in done if r["task"]==task)
            done.append(row)
            atomic_json(root/"results.json",dict(completed=len(done),arms=done))
            atomic_json(root/f"random_{task}.json",control)
            report_metrics(dict(arms_completed=len(done),seed=seed,solved=row["solved"]),stage=f"scored_{task}_{method}")

if __name__=="__main__":
    main()

"""Train one independently seeded GNN, lock the validation minimum, then evaluate."""
import argparse
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from expmon.reporter import atomic_json, report_metrics

from compiled import CompiledColorings, RELAXATIONS
from data import HERE, digest, inputs, partitions, sha_rows
from evaluate import restart_score, score
from models import Coloring, Sudoku

METHODS = ("specific", *RELAXATIONS)
TASKS = ("sudoku", "color5", "color10", "sudoku16")
SEEDS = tuple(range(1479, 1484))

def make_problem(task, device, smoke=False):
    if task.startswith("sudoku"):
        return Sudoku(device, smoke, 4 if task=="sudoku16" else 3)
    return Coloring(int(task[5:]),device,smoke)

def save_weights(path, net):
    tmp=path.with_suffix(".tmp")
    torch.save(net.state_dict(),tmp)
    tmp.replace(path)

def init_hash(net):
    import hashlib
    h=hashlib.sha256()
    for key,value in sorted(net.state_dict().items()):
        h.update(key.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def validation(problem, rows, layout, val_ids, method, steps, seed):
    problem.net.eval()
    total=0.
    denominator=0
    with torch.random.fork_rng(devices=[0] if rows.is_cuda else []):
        torch.manual_seed(seed)
        for start in range(0,len(rows),64):
            part=rows[start:start+64]
            compiled=layout.batch(val_ids[start:start+len(part)].tolist(),rows.device) if layout is not None else None
            batch=problem.prepare(part)
            state=problem.initial(batch)
            loss=0.
            for step in range(steps):
                p,state=problem.advance(batch,state)
                if compiled is not None:
                    loss+=problem.loss(p,batch,method,compiled)*.95**(steps-1-step)
                elif step==steps-1:
                    loss=problem.loss(p,batch,method)
            weight=compiled.term_count if compiled is not None else len(part)
            total+=float(loss)*weight
            denominator+=weight
    assert denominator>0 and math.isfinite(total)
    return total/denominator

def run(task,method,seed,root,base,smoke,checkpoint_dir=None,stop_after=None):
    sudoku=task.startswith("sudoku")
    device="cpu" if smoke else "cuda"
    torch.set_num_threads(1)
    if not smoke:
        assert torch.cuda.device_count()==1 and "H100" in torch.cuda.get_device_name(0)
        x=torch.ones((8,8),device=device,requires_grad=True)
        (x@x).sum().backward()
        assert (x.grad==16).all()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rows,train_ids,val,val_ids=partitions(task,base/"large16",smoke)
    layout=None
    cache_hash=None
    if not sudoku:
        if smoke:
            layout=CompiledColorings.from_graphs(rows.numpy(),int(task[5:]))
        else:
            n=50 if task=="color5" else 100
            archive=f"graphcoloring_{n}_vert_{task[5:]}_color_train.pt"
            layout,meta=CompiledColorings.load(base/("compile_"+task),int(task[5:]),json.loads((HERE/"inputs.json").read_text())[archive]["sha256"],len(rows))
            cache_hash=meta["cache_sha256"]
    net_problem=make_problem(task,device,smoke)
    net=net_problem.net
    epochs=2 if smoke else 5000 if sudoku else 20
    size=2 if smoke else {"sudoku":512,"sudoku16":128,"color5":64,"color10":64}[task]
    depth=1 if sudoku else 3 if smoke else 25
    val_steps=2 if smoke else 10 if sudoku else 25
    interval=1 if smoke or not sudoku else 10
    opt=torch.optim.AdamW(net.parameters(),lr=.0001) if sudoku else torch.optim.Adam(net.parameters(),lr=.001)
    runtime=dict(task=task,method=method,seed=seed,smoke=smoke,epochs=epochs,train_rows=len(train_ids),validation_rows=len(val),
        train_inputs_sha256=sha_rows(rows[train_ids]),validation_inputs_sha256=sha_rows(val),initial_sha256=init_hash(net),
        device="cpu" if smoke else torch.cuda.get_device_name(0),torch=torch.__version__,parameters=sum(p.numel() for p in net.parameters()),
        batch_size=size,train_steps=depth,validation_steps=val_steps,validation_interval=interval,
        compiler_revision=json.loads((HERE/"protocol.json").read_text())["fork"],compiled_cache_sha256=cache_hash,
        sudoku_distinct_inequalities=getattr(net_problem,"edge_count",None))
    root.mkdir(parents=True,exist_ok=False)
    atomic_json(root/"runtime.json",runtime)
    def progress(stage,**metrics):
        if not smoke:
            report_metrics(metrics,stage=task+"_"+method+"_"+stage)
    train=rows[train_ids].to(device);val=val.to(device)
    best=math.inf;selected=0;updates=0;checks=[]
    start_epoch=0
    resume_path=None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True,exist_ok=True)
        resume_path=checkpoint_dir/"epoch.pt"
        if resume_path.exists():
            saved_state=torch.load(resume_path,map_location="cpu",weights_only=True)
            assert saved_state["identity"]==[task,method,seed,runtime["initial_sha256"],runtime["train_inputs_sha256"],runtime["validation_inputs_sha256"]]
            start_epoch,updates,selected,best=saved_state["progress"]
            checks=saved_state["checks"]
            assert start_epoch<=epochs and checks and checks[-1][0]==start_epoch
            net.load_state_dict(saved_state["model"]);opt.load_state_dict(saved_state["optimizer"])
            torch.save(saved_state["best_model"],root/"best.tmp");(root/"best.tmp").replace(root/"best.pt")
            (root/"validation.jsonl").write_text("".join(json.dumps(list(v))+"\n" for v in checks))
            del saved_state
    for epoch in range(start_epoch+1,epochs+1):
        net.train()
        torch.manual_seed(100000*seed+epoch)
        shuffled=torch.randperm(len(train),device=device)
        train_total=0.
        for inds in shuffled.split(size):
            batch=net_problem.prepare(train[inds]);state=net_problem.initial(batch)
            compiled=layout.batch(train_ids[inds.cpu()].tolist(),device) if layout is not None else None
            opt.zero_grad(set_to_none=True)
            loss=0.
            for tick in range(depth):
                p,state=net_problem.advance(batch,state)
                loss+=net_problem.loss(p,batch,method,compiled)*.95**(depth-1-tick)
            loss.backward()
            if not sudoku:
                for param in net.parameters():
                    if param.grad is not None:torch.nn.utils.clip_grad_norm_([param],1.)
                opt.param_groups[0]["lr"]=.001*(.1**(updates//2000))
            opt.step();updates+=1
            train_total+=loss.detach()*len(inds)
        mean_train=float(train_total)/len(train)
        assert math.isfinite(mean_train)
        if epoch==1 or epoch%interval==0:progress("training",epoch=epoch,updates=updates,training_loss=mean_train,seed=seed)
        if epoch%interval:continue
        value=validation(net_problem,val,layout,val_ids,method,val_steps,seed+19877)
        checks.append((epoch,value))
        with (root/"validation.jsonl").open("a") as f:f.write(json.dumps([epoch,value])+"\n")
        if value<best:
            best,selected=value,epoch
            save_weights(root/"best.pt",net)
        if resume_path is not None and (epoch==epochs or epoch%(1 if smoke or not sudoku else 50)==0):
            tmp=resume_path.with_suffix(".tmp")
            # Capture both the optimizer and the selected model before retryable evaluation.
            torch.save(dict(identity=[task,method,seed,runtime["initial_sha256"],runtime["train_inputs_sha256"],runtime["validation_inputs_sha256"]],
                progress=[epoch,updates,selected,best],checks=checks,model=net.state_dict(),optimizer=opt.state_dict(),
                best_model=torch.load(root/"best.pt",map_location="cpu",weights_only=True)),tmp)
            tmp.replace(resume_path)
            if stop_after==epoch:
                return None
    saved=root/"best.pt"
    assert len(checks)==epochs//interval and min(checks,key=lambda r:r[1])==(selected,best)
    lock=dict(best_epoch=selected,validation_loss=best,checks=len(checks),checkpoint_sha256=digest(saved),
              validation_inputs_sha256=runtime["validation_inputs_sha256"],trace_sha256=digest(root/"validation.jsonl"))
    atomic_json(root/"selection.json",lock)
    net.load_state_dict(torch.load(saved,map_location=device,weights_only=True),strict=True)
    net.eval()
    scores={}
    for split in (("test",) if task=="sudoku16" else ("ood",) if sudoku else ("id","ood")):
        raw=inputs(task,split,base/"large16",smoke).to(device)
        number=0 if split=="id" else 1
        cap=4 if smoke else 2000 if sudoku else 2300 if task=="color5" else 1450
        def emit(key,n,solved):progress("eval_"+key,seed=seed,evaluated=n,solved=solved)
        single=score(net_problem,raw,cap,seed+2200000+100000*number,root,split,emit)
        scores[split]=dict(single=single,inputs_sha256=sha_rows(raw))
        if not sudoku:
            scores[split]["restarts"]=restart_score(net_problem,raw,seed+3200000+100000*number,root,split,emit,smoke)
    assert digest(saved)==lock["checkpoint_sha256"]
    result=dict(**runtime,selection=lock,updates=updates,scores=scores,checkpoint_bytes=saved.stat().st_size)
    result["resumed_after_epoch"]=start_epoch
    result["training_release_sha256"]=os.environ.get("GNN_RECOVERY_RELEASE")
    atomic_json(root/"result.json",result)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=TASKS);parser.add_argument("method",choices=METHODS);parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("root",type=Path);parser.add_argument("base",type=Path);parser.add_argument("--smoke",action="store_true");parser.add_argument("--checkpoint-dir",type=Path);parser.add_argument("--stop-after",type=int)
    a=parser.parse_args()
    run(a.task,a.method,a.seed,a.root,a.base,a.smoke,a.checkpoint_dir,a.stop_after)

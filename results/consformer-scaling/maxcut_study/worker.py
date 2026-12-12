"""Train validation-selected paired loss variants and evaluate every locked model on GSET."""
from pathlib import Path
import hashlib
import itertools
import json
import math
import os
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'fork'))
import torch
from torch.nn import functional as F
from expmon.reporter import atomic_json, report_metrics
from model import initial, make_model, neighborhoods, sparse_logits, sparse_step
from objectives import DIMS, compile_edges, cut_values, loss
from prepare_inputs import digest

ROOT=Path(os.environ['EXPERIMENT_RUN_ROOT'])
INPUT=json.loads((HERE/'inputs.json').read_text())
DATA=Path(INPUT['folder'])
PLAN=json.loads((HERE/'plan.json').read_text())
BENCH=json.loads((HERE/'benchmark.json').read_text())


def read(name, edges=False):
    meta=INPUT['files'][name]
    path=DATA/(name+('_edges.pt' if edges else '.pt'))
    assert digest(path)==meta['edge_sha256' if edges else 'sha256']
    assert set(meta['weight_values']) <= {0,1} and 1 in meta['weight_values']
    return torch.load(path,weights_only=True,map_location='cpu')


def arrays():
    train=read('maxcut_100_train').bool()
    valid=read('maxcut_100_test').bool()
    assert train.shape==(9000,100,100) and valid.shape==(1000,100,100)
    def ids(batch):
        return {hashlib.sha256(row.numpy().tobytes()).digest() for row in batch}
    assert ids(train).isdisjoint(ids(valid))
    pairs=compile_edges(100,list(itertools.combinations(range(100),2)))
    # Independently compile two actual graphs. Every other layout uses this identical
    # per-edge decomposition restricted by the verified graph's upper triangle.
    for row in (train[0],valid[0]):
        subset=pairs[:,row[pairs[0],pairs[1]]]
        assert torch.equal(subset,compile_edges(100,list(map(tuple,subset.T.tolist()))))
    return train,valid,pairs


def objective_checks():
    pairs=compile_edges(3,[(0,1),(0,2),(1,2)])
    weights=torch.ones(1,3,dtype=torch.float64)
    edge_list=torch.vstack([pairs,weights.long()])
    for side in itertools.product(range(2),repeat=3):
        sides=torch.tensor([side])
        x=F.one_hot(sides,2).double()
        violations=3-cut_values(sides,edge_list).item()
        for method in DIMS:
            for nll in [False,True]:
                value=loss(x,pairs,weights,method,nll).item()
                assert abs(value-violations*(-math.log(1e-6) if nll else 1))<1e-8
    for method in DIMS:
        for nll in [False,True]:
            logits=torch.tensor([[[.2,.7],[.9,-.4],[-.5,.3]]],dtype=torch.double,requires_grad=True)
            x=logits.softmax(-1)
            value=loss(x,pairs,weights,method,nll)
            def expected(y):
                a,b=y[:,pairs[0]],y[:,pairs[1]]
                violation={'product':a*b,'godel':torch.minimum(a,b),
                           'lukasiewicz':F.relu(a+b-1)}[method].sum(-1)
                return (-torch.log((1-violation).clamp_min(1e-6)) if nll else violation).sum()
            ref=expected(x)
            grads=[torch.autograd.grad(v,logits,retain_graph=True)[0] for v in (ref,value)]
            assert torch.allclose(value,ref) and torch.allclose(*grads) and grads[0].abs().max()>0


def check_kernel(device):
    # Exercise a real optimizer step, then compare inference logits (before stochastic decoding).
    net=make_model(device,small=True)
    edges=compile_edges(5,[(0,1),(0,2),(1,3)]).to(device)
    weighted=torch.vstack([edges,torch.ones_like(edges[:1])])
    state=initial(4,5,device)
    adj=torch.eye(5,dtype=torch.bool,device=device).expand(4,-1,-1).clone()
    adj[:,edges[0],edges[1]]=adj[:,edges[1],edges[0]]=True
    y,_=net(state,adj)
    value=loss(y,edges,torch.ones((4,3),device=device),'product',True)
    opt=torch.optim.AdamW(net.parameters(),lr=.0001)
    value.backward()
    assert torch.isfinite(net.head.weight.grad).all() and net.head.weight.grad.abs().max()>0
    opt.step()
    net.eval()
    with torch.no_grad():
        _,expected=net(state,adj)
        actual=sparse_logits(net,state,neighborhoods(5,weighted.cpu(),device))
        err=float((expected-actual).abs().max())
        assert torch.allclose(actual,expected,atol=1e-5,rtol=1e-5),err
    return err


def save_weights(path,weights):
    temp=path.with_suffix('.tmp')
    torch.save(weights,temp)
    temp.replace(path)


def train_one(folder,train,valid,pairs,method,form,seed,device,smoke=False,*,width=None):
    torch.manual_seed(seed)
    if width is None:
        net=make_model(device,small=smoke)
    else:
        from width_plan import model_for_width
        net=model_for_width(width,device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0001)
    init_hash=hashlib.sha256(net.head.weight.detach().cpu().numpy().tobytes()).hexdigest()
    nll=form=='nll'
    epochs=2 if smoke else PLAN['epochs']
    batch=4 if smoke else 512
    val_interval=1 if smoke else 10
    shuffle=torch.Generator(device=device).manual_seed(seed+64031)
    trace=[]
    best=math.inf
    checkpoint=folder/'best.pt'
    eye=torch.eye(train.size(1),device=device,dtype=torch.bool)
    def forward(raw,steps):
        state=initial(len(raw),raw.size(1),device)
        mask=raw | eye
        for _ in range(steps):state,_=net(state,mask)
        return loss(state,pairs,raw[:,pairs[0],pairs[1]],method,nll)
    for epoch in range(1,epochs+1):
        net.train()
        order=torch.randperm(len(train),generator=shuffle,device=device)
        total=torch.zeros((),device=device)
        for ids in order.split(batch):
            current=forward(train[ids],1)
            opt.zero_grad(set_to_none=True)
            current.backward()
            opt.step()
            total+=current.detach()*len(ids)
        train_loss=float(total/len(train))
        assert math.isfinite(train_loss)
        stats=dict(epoch=epoch,training_loss=train_loss,seed=seed)
        if width is not None:
            stats.update(width=width)
        if epoch%val_interval==0:
            net.eval()
            with torch.inference_mode(),torch.random.fork_rng(devices=[0] if device=='cuda' else []):
                torch.manual_seed(seed+150000)
                val=sum(float(forward(v,2 if smoke else 10))*len(v) for v in valid.split(batch))/len(valid)
            assert math.isfinite(val)
            trace.append((epoch,val))
            if val<best:
                best=val
                save_weights(checkpoint,net.state_dict())
            stats['validation_loss']=val
            atomic_json(folder/'validation.json',trace)
        if epoch==1 or epoch%val_interval==0:
            atomic_json(folder/'progress.json',stats)
            report_metrics(stats,stage='training_'+method+'_'+form)
    assert len(trace)==epochs//val_interval
    selected=min(trace,key=lambda e:e[1])
    lock=dict(epoch=selected[0],validation_loss=selected[1],sha256=digest(checkpoint),seed=seed,
              method=method,form=form,epochs=epochs,initial_head_sha256=init_hash,
              validation_sha256=INPUT['files']['maxcut_100_test']['sha256'])
    if width is not None:
        lock.update(width=width,parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
    atomic_json(folder/'locked_checkpoint.json',lock)
    net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location=device))
    return net.eval(),lock


@torch.inference_mode()
def solve_graph(net,n,edges,device,seed,starts,seconds,*,iterations=(),replay=False,witnesses=None):
    torch.manual_seed(seed)
    groups=neighborhoods(n,edges,device)
    gpu_edges=edges.to(device)
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    captures={}
    if replay and not iterations:
        raise ValueError('A replay needs fixed iteration counts')
    sync()
    start=time.perf_counter()
    state=initial(starts,n,device)
    sides=state.argmax(-1)
    best=cut_values(sides,gpu_edges)
    answers=sides.clone()
    sync()
    step=0
    while True:
        state=sparse_step(net,state,groups)
        sides=state.argmax(-1)
        scores=cut_values(sides,gpu_edges)
        sync()
        if time.perf_counter()-start>seconds:break
        better=scores>best
        answers=torch.where(better[:,None],sides,answers)
        best=torch.maximum(best,scores)
        step+=1
        if step in iterations:
            # Both tensors are replaced, never modified in place. Defer CPU copies.
            captures[step]=(best,answers)
            if replay and step==iterations[-1]:
                break
    idx=int(best.argmax())
    witness=answers[idx].cpu()
    # Score independently on CPU, with source weights and each edge counted once.
    u,v,w=edges
    checked=int(w[witness[u]!=witness[v]].sum())
    assert checked==int(best[idx]) and step>0
    record=dict(cut=checked,steps=step,starts=starts,seconds=seconds,
                per_start_best=best.tolist(),elapsed=time.perf_counter()-start)
    if iterations:
        record['at_step']={}
        for k,(values,solutions) in captures.items():
            j=int(values.argmax())
            solution=solutions[j].cpu()
            cut=int(w[solution[u]!=solution[v]].sum())
            assert cut==int(values[j]) and cut<=checked
            record['at_step'][str(k)]=cut
            if witnesses is not None:
                witnesses[str(k)]=solution.to(torch.uint8)
    return record,witness


def main(lane):
    smoke=lane=='preflight'
    device='cpu' if smoke else 'cuda'
    torch.set_num_threads(1)
    if not smoke:assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
    objective_checks()
    err=check_kernel(device)
    train,valid,pairs=arrays()
    if smoke:
        train,valid=train[:6],valid[:4]
    train,valid,pairs=[v.to(device) for v in (train,valid,pairs)]
    runtime=dict(device='cpu' if smoke else torch.cuda.get_device_name(),torch=torch.__version__,max_sparse_logit_error=err,
                 train_graphs=len(train),validation_graphs=len(valid),compiled_pairs=pairs.size(1))
    atomic_json(ROOT/'runtime.json',runtime)
    runs=[(m,f,1479) for m in DIMS for f in ['standard','nll']] if smoke else PLAN['lanes'][int(lane[4:])-1]
    summaries=[]
    for method,form,seed in runs:
        folder=ROOT/f'{method}_{form}_{seed}';folder.mkdir()
        net,lock=train_one(folder,train,valid,pairs,method,form,seed,device,smoke)
        gsets={}
        for index,(name,config) in enumerate(BENCH.items()):
            if smoke and index>0:break
            meta=INPUT['files'][name]
            edges=read(name,edges=True)
            if smoke:
                edges=edges[:,(edges[:2]<20).all(0)]
            gset,assignment=solve_graph(net,20 if smoke else meta['shape'][1],edges,device,seed+200000+index,
                                       2 if smoke else PLAN['starts'],.2 if smoke else PLAN['seconds'])
            if not smoke:
                gset.update(group=config['group'],bks=config['bks'],gap_pct=100*(1-gset['cut']/config['bks']))
            save_weights(folder/(name+'_assignment.pt'),assignment.to(torch.uint8))
            gsets[name]=gset
            atomic_json(folder/'gset.json',gsets)
            report_metrics(dict(seed=seed,graphs_scored=len(gsets),last_cut=gset['cut']),stage='gset_'+method+'_'+form)
        summary=dict(**lock,gset={k:v['cut'] for k,v in gsets.items()})
        summaries.append(summary)
        atomic_json(ROOT/'results.json',dict(verified=True,runs=summaries,completed=len(summaries)))
        report_metrics({'arms_completed':1 if smoke else len(summaries)},stage='scored_'+method+'_'+form)
    assert len(summaries)==len(runs)

if __name__=='__main__':main(sys.argv[1])

"""Staged on EAI next to the original objective, solver and verified input metadata."""
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import worker as core
from worker import (torch, ROOT, PLAN, INPUT, HERE, BENCH, report_metrics, atomic_json,
                    initial, loss, neighborhoods, sparse_logits, sparse_step, digest, save_weights)
from width_plan import WIDTHS, GRAPHS, model_for_width, read

SPEC = read(HERE/'sweep.json')
BASE = ROOT.parent


def load(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def verify_spec():
    assert __debug__ and os.environ['TAU_BASHRC_SOURCED']=='1'
    assert read(ROOT/'storage_preflight.json')['status']=='passed'
    assert digest(HERE/'sweep.json')==PLAN['sweep_sha256']
    assert SPEC['cohort']=='pilot' and SPEC['parent']==PLAN['parent_campaign']
    cases=[c for lane in PLAN['lanes'] for c in lane]
    assert len(cases)==len(SPEC['tasks'])==60
    assert sorted(cases,key=lambda t:t['task_id'])==sorted(SPEC['tasks'],key=lambda t:t['task_id'])
    assert len({c['task_id'] for c in cases})==60
    assert PLAN['epochs']==5000 and PLAN['starts']==20 and PLAN['seconds']==180
    for split,key in [('train','train'),('test','validation')]:
        assert INPUT['files']['maxcut_100_'+split]['sha256']==SPEC['train'][key+'_sha256']
    assert tuple(g['graph'] for g in SPEC['graphs'])==GRAPHS
    for i,g in enumerate(SPEC['graphs'],27):
        name=g['graph']
        assert list(BENCH)[i]==name and g['parent_graph_index']==i
        assert BENCH[name]['bks']==g['best_known'] and INPUT['files'][name]['edge_sha256']==g['edge_sha256']
        for s in (1479,1480):
            assert SPEC['graph_seeds'][str(s)][name]==s+200000+i


def parent(case,device):
    folder=Path(case['checkpoint']).parent
    assert folder.is_relative_to(Path('/mnt/home/generic_consformer')/SPEC['parent'])
    assert case['width']==128 and case['action']=='replay_iterations_only'
    lock=read(folder/'locked_checkpoint.json')
    assert lock['sha256']==case['checkpoint_sha256']==digest(folder/'best.pt')
    assert all(lock[k]==case[k] for k in ['seed','method','form'])
    assert lock['epoch']==case['selected_epoch'] and lock['epochs']==5000
    assert lock['validation_sha256']==SPEC['train']['validation_sha256']
    prior=read(folder/'gset.json')
    for g in GRAPHS:
        assert prior[g]['cut']==case['primary_cuts'][g]
        assert prior[g]['steps']>0 and (prior[g]['starts'],prior[g]['seconds'])==(20,180)
    net=model_for_width(128,device)
    net.load_state_dict(load(folder/'best.pt'),strict=True)
    return net.eval(),lock,prior


def training_probe(width,device,arrays,steps):
    torch.manual_seed(1479)
    train,valid,pairs=arrays
    batch=512 if device=='cuda' else 4
    net=model_for_width(width,device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0001)
    x=train[:batch]
    adj=x | torch.eye(x.size(1),device=device,dtype=torch.bool)
    weights=x[:,pairs[0],pairs[1]]
    def update():
        pred,_=net(initial(batch,100,device),adj)
        value=loss(pred,pairs,weights,'product',False)
        opt.zero_grad(set_to_none=True)
        value.backward()
        opt.step()
        return value.detach()
    first=float(update())
    grad=float(net.head.weight.grad.norm())
    assert math.isfinite(first) and math.isfinite(grad) and grad>0
    if device=='cuda': torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(steps): last=update()
    last=float(last)
    duration=time.perf_counter()-start
    assert math.isfinite(last)
    with torch.inference_mode():
        net.eval()
        # Tiny, synthetic graph for dense vs sparse agreement. No GSET scoring.
        edges=torch.tensor([[0,1,1,2,3],[1,2,4,3,4],[1,1,1,1,1]])
        dense=torch.eye(5,dtype=torch.bool).repeat(4,1,1)
        u,v=edges[:2]
        dense[:,u,v]=dense[:,v,u]=True
        state=initial(4,5,device)
        _,ref=net(state,dense.to(device))
        actual=sparse_logits(net,state,neighborhoods(5,edges,device))
        err=float((actual-ref).abs().max())
        assert torch.allclose(actual,ref,atol=5e-5,rtol=5e-5),err
    return net,dict(width=width,parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                    batch=batch,first_loss=first,head_grad_norm=grad,last_loss=last,steps_per_second=steps/duration,
                    sparse_logit_error=err)


def preflight(arrays):
    checks=[]
    for w in WIDTHS:
        net,stats=training_probe(w,'cpu',arrays,1)
        assert stats['parameters']==WIDTHS[w]
        checks.append(stats)
        del net
    # Exercise the exact checkpoint selection and sparse capture logic end to end.
    folder=ROOT/'smoke'
    folder.mkdir()
    train,valid,pairs=arrays
    net,lock=core.train_one(folder,train[:6],valid[:4],pairs,'product','standard',1479,'cpu',True,width=40)
    assert lock['parameters']==WIDTHS[40] and lock['epochs']==2
    edges=torch.tensor([[0,1,2],[1,2,3],[1,1,1]])
    captured={}
    rec,_=core.solve_graph(net,4,edges,'cpu',1479,2,10,iterations=[1,3],replay=True,witnesses=captured)
    assert rec['steps']==3 and list(captured)==['1','3']
    anchors=[c for c in SPEC['tasks'] if c['width']==128]
    for c in anchors:
        net,_,_=parent(c,'cpu')
        del net
    assert len(anchors)==12
    return dict(verified=True,checks=checks,parents=len(anchors),completed=5)


@torch.inference_mode()
def timing(net):
    # Synthetic 10k-vertex ring lattice with twelve neighbors per vertex.
    n=10000
    u=torch.arange(n).repeat(6)
    v=(u+torch.arange(1,7).repeat_interleave(n))%n
    edges=torch.stack([u,v,torch.ones_like(u)])
    groups=neighborhoods(n,edges,'cuda')
    state=initial(20,n,'cuda')
    state=sparse_step(net,state,groups)
    torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(5):
        state=sparse_step(net,state,groups)
        torch.cuda.synchronize()
    return 5/(time.perf_counter()-start)


def benchmark(arrays):
    checks=[]
    for w in [40,408]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        net,stats=training_probe(w,'cuda',arrays,6)
        stats['train_peak_bytes']=torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        stats['solver_steps_per_second']=timing(net)
        stats['solve_peak_bytes']=torch.cuda.max_memory_allocated()
        assert stats['parameters']==WIDTHS[w] and stats['solver_steps_per_second']>0
        checks.append(stats)
        report_metrics(dict(arms_completed=len(checks),width=w),stage='tested_width_'+str(w))
        del net
    # Commit common checkpoints before any held-out scoring, leaving timing margin.
    limit=min(x['solver_steps_per_second'] for x in checks)*PLAN['seconds']/8
    iterations=[i for i in (1,8,32,128,512,2048) if i<=limit]
    assert len(iterations)>=2
    return dict(verified=True,checks=checks,iterations=iterations,completed=2)


def run_case(case,arrays,iterations,done):
    width=case['width']
    replay=case['action']=='replay_iterations_only'
    assert replay==(width==128) and case['parameters']==WIDTHS[width]
    folder=ROOT/case['task_id']
    folder.mkdir()
    started=time.perf_counter()
    if replay:
        net,lock,prior=parent(case,'cuda')
        atomic_json(folder/'parent_lock.json',lock)
    else:
        net,lock=core.train_one(folder,*arrays,case['method'],case['form'],case['seed'],'cuda',width=width)
        assert lock['parameters']==WIDTHS[width] and lock['width']==width and lock['epochs']==5000
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==WIDTHS[width]
    train_seconds=time.perf_counter()-started
    scores={}
    for g in SPEC['graphs']:
        name=g['graph']
        graph_seed=SPEC['graph_seeds'][str(case['seed'])][name]
        edges=core.read(name,edges=True)
        captured={}
        score,solution=core.solve_graph(net,g['vertices'],edges,'cuda',graph_seed,20,180,
                  iterations=iterations,replay=replay,witnesses=captured)
        if replay:
            assert prior[name]['steps']>=max(iterations) and score['steps']==max(iterations)
            source=prior[name]
        else:
            source=score
            save_weights(folder/(name+'_assignment.pt'),solution.to(torch.uint8))
        assert list(score['at_step'])==list(map(str,iterations))
        assert max(score['at_step'].values())<=source['cut']
        save_weights(folder/(name+'_fixed.pt'),captured)
        scores[name]=dict(cut=source['cut'],steps=source['steps'],at_step=score['at_step'],graph_seed=graph_seed,
                          bks=g['best_known'],starts=source['starts'],seconds=source['seconds'])
        atomic_json(folder/'gset.json',scores)
        atomic_json(folder/(name+'_detail.json'),score)
        report_metrics(dict(arms_completed=done,seed=case['seed'],width=width,graphs_scored=len(scores),
                            last_cut=source['cut'],iterations=source['steps']),stage='gset_'+case['task_id'])
    best=sum(x['bks'] for x in scores.values())
    actual=sum(x['cut'] for x in scores.values())
    return dict(task_id=case['task_id'],width=width,parameters=WIDTHS[width],seed=case['seed'],method=case['method'],
                form=case['form'],action=case['action'],epoch=lock['epoch'],epochs=lock['epochs'],
                checkpoint_sha256=lock['sha256'],initial_head_sha256=lock['initial_head_sha256'],
                validation_loss=lock['validation_loss'],train_or_load_seconds=train_seconds,
                total_seconds=time.perf_counter()-started,gap_pct=100*(best-actual)/best,graphs=scores)


def main(lane):
    verify_spec()
    torch.set_num_threads(1)
    device='cpu' if lane=='preflight' else 'cuda'
    runtime=dict(device=device,torch=torch.__version__,shell_init=os.environ['TAU_BASHRC_PATH'],attention='masked dense training, neighbor-list sparse evaluation')
    if device=='cuda':
        assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
        runtime.update(device=torch.cuda.get_device_name(),smi=subprocess.check_output(
            ['nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader'],text=True).strip())
    core.objective_checks()
    runtime['logit_error']=core.check_kernel(device)
    arrays=tuple(x.to(device) for x in core.arrays())
    runtime.update(train_graphs=len(arrays[0]),validation_graphs=len(arrays[1]),compiled_pairs=arrays[2].size(1))
    atomic_json(ROOT/'runtime.json',runtime)
    report_metrics(dict(arms_completed=0,train_graphs=len(arrays[0])),stage='inputs_and_gradients_verified')
    if lane=='preflight':
        result=preflight(arrays)
    elif lane=='benchmark':
        result=benchmark(arrays)
    else:
        bench=BASE/'benchmark'
        assert read(bench/'status.json')['status']=='done'
        tests=read(bench/'results.json')
        assert tests['verified'] and tests['completed']==2
        iterations=tests['iterations']
        runs=[]
        cases=PLAN['lanes'][int(lane.removeprefix('lane'))-1]
        for case in cases:
            row=run_case(case,arrays,iterations,len(runs))
            runs.append(row)
            result=dict(verified=True,iterations=iterations,benchmark_sha256=digest(bench/'results.json'),
                        completed=len(runs),runs=runs)
            atomic_json(ROOT/'results.json',result)
            report_metrics(dict(arms_completed=len(runs),last_gap_pct=row['gap_pct']),stage='scored_'+case['task_id'])
        assert len(runs)==len(cases)
    atomic_json(ROOT/'results.json',result)
    metrics=dict(arms_completed=result['completed'])
    if 'runs' in result:
        metrics.update(graphs_evaluated=8*len(runs),last_gap_pct=runs[-1]['gap_pct'])
    report_metrics(metrics,stage='verified_'+lane)


if __name__=='__main__':
    main(sys.argv[1])

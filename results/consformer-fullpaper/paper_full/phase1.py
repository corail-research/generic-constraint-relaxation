"""Public ConsFormer and CPMpy ConsFormer with the same minibatches and search budget."""
import torch,math,json,time
from pathlib import Path
from torch.nn import functional as F
from cpmpy.consformer.model.criterion import _primitive_violation
from cpmpy.consformer.benchmark.validate import build_instance
from cpmpy.consformer.sudoku import build_sudoku_N_neq
from consformer.criterion import CustomGCOLLossDot,CustomSudokuLossMSE
from compiled import CompiledColorings
from data import COMPILED,inputs,partitions,sha_rows
from expmon.reporter import report_metrics

HERE=Path(__file__).resolve().parent
DIMS={'godel':0,'lukasiewicz':1,'product':2}


def units(device):
    v=torch.arange(81,device=device).view(9,9)
    return torch.cat([v,v.T,v.view(3,3,3,3).permute(0,2,1,3).reshape(9,9)])


def sudoku_edges(device):
    inst=build_instance('AllDifferent (decomposed)',build_sudoku_N_neq().constraints)
    raw=inst.edges['!='][0,0]
    u,v=(raw[k].to(device).long() for k in ('lhs','rhs'))
    scopes=units(device)
    expected=torch.cat([torch.combinations(unit) for unit in scopes])
    actual=torch.stack([torch.minimum(u,v),torch.maximum(u,v)],1)
    assert len(expected)==972 and len(actual)==810
    assert sorted(actual.tolist())==sorted(expected.unique(dim=0).tolist())
    return u,v


def train_data(c,device,smoke):
    task,k=c['task'],c['size']
    rows,tr,valid,vi=partitions(task,None,smoke)
    if not smoke:
        assert len(tr)==c['train_count'] and len(valid)==(1000 if task=='sudoku' else 500)
    if task=='sudoku':
        edges=sudoku_edges(device)
        def collect(raw,ids):
            return [(raw[idx].to(device),edges) for idx in ids.split(c['batch'])]
        batches,validation=collect(rows,tr),collect(valid,torch.arange(len(valid)))
    else:
        assert set(tr.tolist()).isdisjoint(vi.tolist()) and len(tr)+len(vi)==len(rows)
        if smoke:
            layout=CompiledColorings.from_graphs(rows.numpy(),k)
        else:
            spec=json.loads((HERE/'compile_meta.json').read_text())[task]
            layout,meta=CompiledColorings.load(COMPILED/('compile_'+task),k,spec['archive_sha256'],9000)
            assert meta==spec
        def collect(ids):
            results=[]
            for idx in ids.split(c['batch']):
                raw=rows[idx].to(device)
                edges=layout.batch(idx.tolist(),device).endpoints()
                b,u,v=edges
                assert len(b)==int(raw.sum())//2 and raw[b,u,v].all()
                results.append((raw,edges))
            return results
        batches,validation=collect(tr),collect(vi)
    return batches,validation,dict(train_sha256=sha_rows(rows[tr]),validation_sha256=sha_rows(valid),
                                   training=len(tr),validation=len(valid))


def begin(c,raw):
    k=c['size']
    b,n=raw.shape[:2]
    state=F.one_hot(torch.randint(k,(b,n),device=raw.device),k).float()
    if c['task']=='sudoku':
        active=raw==0
        state=torch.where(active[:,:,None],state,F.one_hot((raw-1).clamp_min(0),k).float())
        adj=torch.ones((b,n,n),device=raw.device,dtype=torch.bool)
    else:
        adj=raw | torch.eye(n,device=raw.device,dtype=torch.bool)
        active=torch.ones((b,n),device=raw.device,dtype=torch.bool)
    return state,adj,active


def objective(c,x,raw,edges):
    sudoku=c['task']=='sudoku'
    m=c['method']
    if m=='original':
        return CustomSudokuLossMSE()(x) if sudoku else CustomGCOLLossDot()(x,raw)
    if sudoku:
        if m=='dedicated':
            # Table 2 explicitly gives absolute count deviations. The original uses squared errors.
            return (x[:,units(x.device)].sum(2)-1).abs().sum()/len(x)
        u,v=edges
        left,right=x[:,u],x[:,v]
    else:
        b,u,v=edges
        left,right=x[b,u],x[b,v]
        if m=='dedicated':
            return (left*right).sum()/len(x)
    return _primitive_violation('!=',left,right,DIMS[m],log_loss=c['nll']).sum()/len(x)


def forward(c,net,batch,steps):
    raw,edges=batch
    x,adj,active=begin(c,raw)
    for _ in range(steps):
        x=net(x,adj,active)[0]
    return objective(c,x,raw,edges)


@torch.no_grad()
def evaluate(c,net,device,smoke,progress):
    task=c['task']
    sudoku=task=='sudoku'
    limit=c['iterations']
    out={}
    for index,split in enumerate(('id','ood')):
        torch.manual_seed(c['seed']+100000+index)
        rows=inputs(task,'validation' if split=='id' and sudoku else split,None,smoke)
        assert len(rows)==(8 if smoke else (1000 if split=='id' else 18000) if sudoku else 1200)
        hits=[]
        histogram={s:0 for s in (1,10,100,500,1000,limit) if s<=limit}
        for raw in rows.split(64):
            raw=raw.to(device)
            if not sudoku:
                b,u,v=raw.triu(1).nonzero(as_tuple=True)
            else: scopes=units(device)
            hit=torch.zeros(len(raw),device=device,dtype=torch.bool)
            timed=hit.clone()
            if device=='cuda':torch.cuda.synchronize()
            start=time.perf_counter()
            x,adj,active=begin(c,raw)
            for i in range(1,limit+1):
                x=net(x,adj,active)[0]
                z=x.argmax(-1)
                if sudoku:
                    success=(z[:,scopes].sort(-1).values==torch.arange(9,device=device)).all((1,2))
                    success &= (active | (z+1==raw)).all(1)
                else:
                    bad=torch.zeros(len(raw),device=device,dtype=torch.long)
                    bad.index_add_(0,b,(z[b,u]==z[b,v]).long())
                    success=bad==0
                hit |= success
                done=bool(hit.all())
                if sudoku or time.perf_counter()-start<=10:
                    timed=hit.clone()
                if i in histogram:histogram[i]+=int(hit.sum())
                if done:
                    for j in histogram:
                        if j>i:histogram[j]+=len(raw)
                    break
            hits.extend(timed.tolist())
            progress('eval_'+split,dict(evaluated=len(hits),solved=sum(hits)))
        out[split]=dict(total=len(rows),solved=sum(hits),fixed_solved=histogram[limit],by_step=histogram,
                        sha256=sha_rows(rows),timed=not sudoku)
        assert out[split]['solved']<=histogram[limit]<=len(rows)
    return out

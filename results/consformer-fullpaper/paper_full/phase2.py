"""Batched evaluation of the CPMpy fork's actual constraint DAG and packed loss."""
import hashlib, json, math
from pathlib import Path
import torch
from torch.nn import functional as F
from cpmpy.consformer.instance import CPM_instance
from cpmpy.consformer.model import criterion as loss
from cpmpy.transformations.normalize import toplevel_list
from problems import stream,GRIDS,key_digest
from phase1 import DIMS

HERE=Path(__file__).resolve().parent


def compile_batch(c,split,device,smoke,progress):
    f,n=c['task'],c['size']
    static=f not in GRIDS
    count=(4 if smoke else c['train_count'] if split=='train' else 500)
    items=[]
    keys=[]
    for model,key in stream(f,n,split,1 if static else count):
        inst=CPM_instance(model.constraints)
        inst.decompose_model(inst.base_cpm_expr)
        items.append(inst)
        keys.append(key_digest(key))
        if len(items)%256==0:progress('decompose_'+split,dict(instances=len(items)))
    if static:keys*=count
    # All nonogram starts are cell indices. This holds even if a smoke sample lacks long offsets.
    lb=1 if f=='interval' else 0
    width={'golfers':3,'interval':n,'magic':n,'nonogram':n,'minesweeper':2}[f]
    al=min(lb,min(i.aug_domain_lb for i in items))
    ah=max(lb+width-1,max(i.aug_domain_ub for i in items))
    length=max(i.var_count for i in items)
    aug=max(i.aug_var_count for i in items)
    for inst in items:
        assert lb<=inst.domain_lb and inst.domain_ub<lb+width
        inst.initialize_base_model(lb,width,length)
        inst.initialize_augmented_model(al,ah-al+1,aug)
        assert set(inst.global_cons)<=set(loss.GLOBAL_LOSSES)
        assert not loss.loss_check_misses_solutions(inst)
    digest=hashlib.sha256(b''.join(keys)).hexdigest()
    if split=='test' and not smoke:
        ref=json.loads((HERE/'phase2_cpsat.json').read_text())
        row=next(r for r in ref['rows'] if r['task']==f and r['n']==n)
        assert row['input_sha256']==digest and row['count']==count
    batch_size=c['batch'] if split=='train' else 128
    batches=[]
    for start in range(0,count,batch_size):
        b=min(batch_size,count-start)
        subset=items if static else items[start:start+b]
        def collect(fn):
            t=torch.stack([fn(i) for i in subset]).to(device)
            return t.expand(b,*t.shape[1:]) if static else t
        adj=collect(lambda i:i.base_global_adj_matrix.bool())
        mod=collect(lambda i:i.base_var_inds)
        values=collect(lambda i:i.base_preassigned_vals)
        padding=collect(lambda i:torch.arange(length)>=i.var_count)
        masks=collect(lambda i:i.get_domain_onehot_masks())
        features=collect(lambda i:i.get_domain_features())
        fixed=F.one_hot((values-lb).clamp_min(0),width).float().masked_fill(padding[:,:,None],0)
        assert torch.isfinite(masks).any(-1).all()
        if c['rpe']=='mask':assert adj.any(-1).all()
        batches.append(dict(items=subset,adj=adj,mod=mod,fixed=fixed,padding=padding,masks=masks,
                            features=features,lb=lb,cache={},static=static))
    return batches,dict(count=count,width=width,unique=len(set(keys)),sha256=digest),keys


def begin(batch):
    free=F.one_hot((torch.rand_like(batch['fixed'])+batch['masks']).argmax(-1),batch['fixed'].size(-1)).float()
    return torch.where(batch['mod'].unsqueeze(-1),free,batch['fixed'])


def advance(net,b,x):
    return net(x,b['adj'],b['mod'],padding_mask=b['padding'],domain_mask=b['masks'],domain_features=b['features'])[0]


def violations(c,b,x,hard=False):
    ld=2 if hard else DIMS[c['method']]
    items,cache=b['items'],b['cache']
    data=x.unsqueeze(0 if b['static'] else 1)
    X,P=loss.build_augmented_predictions_batched(data,items,ld,use_nested_loss_dim=True,cache=cache)
    v=loss.calculate_parallel_loss((X,P),items,ld,per_instance=True,cache=cache,log_loss=c['nll'] and not hard)
    groups=loss._cached(cache,'globals',lambda:loss._concat_globals(items,X.device))
    for name,g in groups.items():
        # The pinned trainer applies log_loss to the primitives and leaves dedicated globals unchanged.
        v.index_add_(1,g['inst'],loss.GLOBAL_LOSSES[name](X,g,ld))
    return v.flatten()


def forward(c,net,b):
    x=advance(net,b,begin(b))
    return violations(c,b,x).mean()


def verify(inst,row):
    inst.set_variables_values(row,ignore_var_inds=True)
    assert all(bool(cons.value()) for cons in toplevel_list(inst.base_cpm_expr))


@torch.no_grad()
def evaluate(c,net,device,smoke,progress,train_keys):
    batches,meta,keys=compile_batch(c,'test',device,smoke,progress)
    train=set(train_keys)
    meta['test_draws_seen_in_train']=sum(k in train for k in keys)
    torch.manual_seed(c['seed']+100000)
    solved=0
    processed=0
    for b in batches:
        x=begin(b)
        hit=torch.zeros(len(x),device=device,dtype=torch.bool)
        answer=torch.zeros_like(x[:,:,0],dtype=torch.long)
        for step in range(c['iterations']):
            x=advance(net,b,x)
            discrete=x.argmax(-1)
            exact=F.one_hot(discrete,x.size(-1)).float()
            ok=violations(c,b,exact,True)<loss.SOLVED_VIOLATION_TOL
            answer=torch.where((ok&~hit)[:,None],discrete+b['lb'],answer)
            hit|=ok
            if hit.all():break
        chosen=hit.nonzero().flatten().tolist()
        for j in chosen:
            verify(b['items'][0 if b['static'] else j],answer[j].cpu())
        solved+=len(chosen)
        processed+=len(x)
        progress('evaluate',dict(evaluated=processed,solved=solved))
    assert processed==meta['count']
    return {'test':dict(**meta,total=processed,solved=solved)}

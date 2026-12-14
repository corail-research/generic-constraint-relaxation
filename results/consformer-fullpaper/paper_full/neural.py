"""Independent seed runs. Match the paper's epochs and evaluate both benchmarks at selection."""
import gc,hashlib,json,math,os,random,sys,time
from pathlib import Path
import torch
import numpy as np
from expmon.reporter import report_metrics,atomic_json
from cpmpy.consformer.model.consformer import build_consformer,get_hyperparameters
from consformer.solvers import ConsFormer
from data import digest
import phase1,phase2
from protocol import settings,plan,config

ROOT=Path(os.environ['EXPERIMENT_RUN_ROOT'])
HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'campaign.json').read_text())


def model(c,k):
    w=c['width']
    if c['method']=='original':
        return ConsFormer(input_size=k,embedding_size=w,hidden_size=w,num_heads=c['heads'],expand_size=w,
                         output_size=k,drop_out=c['dropout'],num_layers=c['layers'],vocab_size=k,
                         subset_threshold=1-c['rho'],ape_dim=c['ape'],rpe=c['rpe'],tau=.1)
    hp=get_hyperparameters(k,dict(hidden_size=w,dropout=c['dropout'],head_count=c['heads'],layer_count=c['layers'],
        ape_dim=c['ape'],rpe=c['rpe'],subset_threshold=1-c['rho'],hard_random_init=True,learning_rate=c['lr'],
        loss_dim=phase1.DIMS.get(c['method'],1),use_nested_loss_dim=True,log_loss=c['nll'],batch_size=c['batch'],
        domain_encoding=c['domain']))
    return build_consformer(hp)


def save(path,net):
    tmp=path.with_suffix('.tmp')
    torch.save(net.state_dict(),tmp)
    tmp.replace(path)


def run(case,device,smoke,index):
    c=dict(case)
    if smoke:c.update(batch=4,epochs=1,iterations=3)
    name=c['tag']
    folder=ROOT/name
    folder.mkdir()
    seed=c['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start=time.monotonic()
    def progress(stage,metrics):
        report_metrics(dict(**metrics,arms_completed=index,seed=seed),stage=name+'_'+stage)
    progress('inputs',dict(epoch=0))
    if c['phase']==1:
        batches,validation,meta=phase1.train_data(c,device,smoke)
        k=c['size']
    else:
        batches,meta,keys=phase2.compile_batch(c,'train',device,smoke,progress)
        k=meta['width']
    if not smoke:
        assert len(batches)==math.ceil(c['train_count']/512)
    torch.manual_seed(seed)
    net=model(c,k).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'])
    assert len(net.transformer_blocks)==c['layers'] and net.head.out_features==k
    runtime=dict(case=c,smoke=smoke,train=meta,params=sum(x.numel() for x in net.parameters() if x.requires_grad),
                 initial_head=hashlib.sha256(net.head.weight.detach().cpu().numpy().tobytes()).hexdigest(),
                 device='cpu' if smoke else torch.cuda.get_device_name(),torch=torch.__version__,job_id=os.environ['EAI_JOB_ID'])
    atomic_json(folder/'runtime.json',runtime)
    best=math.inf
    file=folder/'selected.pt'
    trace=[]
    update=0
    first=None
    for epoch in range(1,c['epochs']+1):
        net.train()
        total=torch.zeros((),device=device)
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            loss=phase1.forward(c,net,batch,1) if c['phase']==1 else phase2.forward(c,net,batch)
            loss.backward()
            if update==0:
                first=float(net.head.weight.grad.norm())
                assert math.isfinite(first) and torch.isfinite(loss).item()
            opt.step()
            total+=loss.detach()
            update+=1
            if update==1:
                runtime.update(first_head_gradient=first,first_loss=float(loss.detach()),steps=1)
                atomic_json(ROOT/'runtime.json',runtime)
                progress('optimizer',dict(epoch=epoch,updates=1,first_head_gradient=first))
        value=float(total)/len(batches)
        assert math.isfinite(value)
        if epoch==1 or epoch%25==0 or epoch==c['epochs']:
            metrics=dict(epoch=epoch,updates=update,loss=value,first_head_gradient=first)
            atomic_json(folder/'progress.json',metrics)
            progress('training',metrics)
        if c['phase']==1 and (smoke or epoch%10==0):
            net.eval()
            with torch.no_grad(), torch.random.fork_rng(devices=[0] if device=='cuda' else []):
                torch.manual_seed(seed+150000)
                valid=sum(float(phase1.forward(c,net,b,2 if smoke else 10))*len(b[0]) for b in validation)/meta['validation']
            assert math.isfinite(valid)
            trace.append([epoch,valid])
            if valid<best:
                best=valid
                save(file,net)
            atomic_json(folder/'validation.json',trace)
    assert update==len(batches)*c['epochs']
    if c['phase']==1:
        assert len(trace)==(1 if smoke else 500)
        chosen=min(trace,key=lambda row:row[1])[0]
        save(folder/'final.pt',net)
    else:
        chosen=c['epochs']
        save(file,net)
    lock=dict(epoch=chosen,updates=update,checkpoint=str(file),sha256=digest(file),selection='validation' if trace else 'final',
              validation_checks=len(trace),final_sha256=digest(folder/'final.pt') if trace else digest(file))
    atomic_json(folder/'locked.json',lock)
    state=torch.load(file,weights_only=True,map_location=device)
    net.load_state_dict(state,strict=True)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert digest(file)==lock['sha256']
    net.eval()
    del state,batches,opt
    if c['phase']==1:
        scores=phase1.evaluate(c,net,device,smoke,progress)
    else:
        scores=phase2.evaluate(c,net,device,smoke,progress,keys)
    result=dict(**runtime,locked=lock,scores=scores,elapsed=time.monotonic()-start)
    atomic_json(folder/'result.json',result)
    return dict(tag=name,sha256=lock['sha256'],epoch=chosen,steps=update,scores=scores,params=runtime['params'],
                elapsed=result['elapsed'],result_sha256=digest(folder/'result.json'),gradient=first)


def main(lane):
    assert __debug__ and os.environ['TAU_BASHRC_SOURCED']=='1'
    assert json.loads((ROOT/'storage_preflight.json').read_text())['status']=='passed'
    assert PLAN['lanes']==plan()
    torch.set_num_threads(1)
    smoke=lane=='preflight'
    device='cpu' if smoke else 'cuda'
    if smoke:
        runs=[config(*spec,1479) for spec in sum(settings(),[])]
    else:
        assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
        a=torch.ones((16,16),device=device,requires_grad=True)
        (a@a).sum().backward()
        assert (a.grad==32).all().item()
        runs=PLAN['lanes'][int(lane[4:])-1]
    rows=[]
    for index,case in enumerate(runs):
        rec=run(case,device,smoke,index)
        rows.append(rec)
        atomic_json(ROOT/'summary.json',rows)
        report_metrics(dict(arms_completed=len(rows)),stage='scored_'+case['tag'])
        gc.collect()
        if not smoke:torch.cuda.empty_cache()
    assert len(rows)==len(runs)
    atomic_json(ROOT/'results.json',dict(completed=len(rows),verified=True,smoke=smoke,job_id=os.environ['EAI_JOB_ID'],
                 device='cpu' if smoke else torch.cuda.get_device_name(),runs=rows))
    report_metrics(dict(arms_completed=len(rows)),stage='verified_'+lane)


if __name__=='__main__':main(sys.argv[1])

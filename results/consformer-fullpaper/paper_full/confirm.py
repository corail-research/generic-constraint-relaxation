"""Check the complete CP-SAT solution sets and full training and test generators on YUL201."""
import gc, json, os, random, sys
from pathlib import Path
import torch
import ortools
from cpmpy.consformer.benchmark import validate as v
from expmon.reporter import report_metrics, atomic_json
import phase2
from protocol import config, EXTRA
from neural import model

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['EXPERIMENT_RUN_ROOT'])


def full_positives(row):
    name=row['case']
    glob,prims=v.PROBLEMS[name]()
    cons=[glob,*prims]
    variables=v.get_vars(cons)
    rng=random.Random(3721)
    # No reservoir sampling or time/solution cutoff. A native OPTIMAL status certifies enumeration.
    solver=v.Model(v.for_ortools(glob,prims))
    solutions=[]
    def collect():solutions.append([int(var.value()) for var in variables])
    n,_=solver.solveAll(solver='ortools',display=collect)
    assert solver.status().exitstatus.name=='OPTIMAL',str(solver.status())
    assert n==len(solutions)==row['n_solutions'] and 0<row['density']<.01,(name,n,len(solutions),row['n_solutions'])
    assert all(v.satisfied(cons,variables,s) for s in solutions)
    inst=v.build_instance(name,cons)
    negatives=[]
    while len(negatives)<256:
        values=[rng.randint(var.lb,var.ub) for var in variables]
        if not v.satisfied(cons,variables,values):negatives.append(values)
    margins={}
    for ld in (0,1,2):
        for start in range(0,n,512):
            pos=v.parallel_losses(v.one_hot(solutions[start:start+512],inst),inst,ld)
            assert len(pos)==min(512,n-start) and (pos==0).all(),(name,ld,pos.max())
        neg=v.parallel_losses(v.one_hot(negatives,inst),inst,ld)
        assert len(neg)==len(negatives) and (neg>0).all() and torch.isfinite(neg).all()
        margins[str(ld)]=float(neg.min())
    return dict(case=name,solutions=n,negatives=len(negatives),min_negative=margins)


def check_batches(task,size,progress):
    c=config(task,size,'product',True,1479)
    out=dict(task=task,size=size)
    for split in ('train','test'):
        batches,meta,keys=phase2.compile_batch(c,split,'cpu',False,progress)
        if split=='train':
            train=set(keys)
            assert len(keys)==c['train_count']
        else:
            meta['seen_in_train']=sum(k in train for k in keys)
            assert len(keys)==500
        meta['batches']=len(batches)
        out[split]=meta
        for method in ('product','lukasiewicz'):
            cfg=dict(c,method=method)
            net=model(cfg,meta['width'])
            count=0
            for batch in batches:
                batch['cache'].clear()
                value=phase2.forward(cfg,net,batch)
                value.backward()
                assert torch.isfinite(value) and torch.isfinite(net.head.weight.grad).all()
                net.zero_grad(set_to_none=True)
                count+=batch['mod'].size(0)
            assert count==meta['count']
        del batches,batch,net,value
        gc.collect()
    return out


def main():
    assert __debug__ and ortools.__version__=='9.14.6206'
    assert json.loads((ROOT/'storage_preflight.json').read_text())['status']=='passed'
    torch.manual_seed(412)
    torch.set_num_threads(1)
    results=dict(job_id=os.environ['EAI_JOB_ID'],globals=[],inputs=[],completed=0)
    def progress(name,metrics):
        report_metrics(dict(arms_completed=results['completed'],**metrics),stage=name)
    def record(name,key,row):
        results[key].append(row)
        results['completed']+=1
        atomic_json(ROOT/'summary.json',results)
        progress(name,{})
    for row in json.loads((HERE/'globals.json').read_text())['rows']:
        record('checked_'+row['case'],'globals',full_positives(row))
    for task,size in EXTRA:
        record('checked_'+task+str(size),'inputs',check_batches(task,size,progress))
    assert results['completed']==31
    atomic_json(ROOT/'results.json',dict(results,verified=True))
    progress('verified',{})


if __name__=='__main__':main()

"""Each lane owns a disjoint list of task, loss and seed triples."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch

from data import HERE, prepare_large, inputs, digest
from expmon.reporter import atomic_json, report_metrics
from worker import METHODS, TASKS

def preflight(root,base):
    from compiled import build_archive, CompiledColorings, RELAXATIONS
    from models import Coloring
    torch.set_num_threads(1)
    large=prepare_large(base/"large16")
    caches={}
    for task in ("color5","color10"):
        colors=int(task[5:]);n=50 if colors==5 else 100
        rows=inputs(task,"train",base/"large16")
        sha=json.loads((HERE/"inputs.json").read_text())[f"graphcoloring_{n}_vert_{colors}_color_train.pt"]["sha256"]
        folder=base/("compile_"+task);folder.mkdir()
        caches[task]=build_archive(rows.numpy(),colors,folder,sha,workers=3,
             progress=lambda count:report_metrics(dict(graphs_compiled=count),stage="compile_"+task))
        layout,_=CompiledColorings.load(folder,colors,sha,len(rows))
        # Compare the native loss and logit gradients with an independent calculation on raw graph edges.
        rng=torch.Generator().manual_seed(20261209)
        batch=rows[:4]; ix,l,r=batch.tril(-1).nonzero(as_tuple=True)
        compiled=layout.batch(range(len(batch)),"cpu")
        z=torch.randn((*batch.shape[:2],colors),generator=rng,dtype=torch.float64,requires_grad=True)
        p=z.softmax(-1);a,b=p[ix,l],p[ix,r]
        for method,(dim,log) in RELAXATIONS.items():
            violation=(torch.minimum(a,b) if dim==0 else (a+b-1).relu() if dim==1 else a*b).sum(-1)
            expected=(-(1-violation).clamp_min(1e-6).log() if log else violation).mean()
            actual=compiled(p,method)
            g,=torch.autograd.grad(actual,z,retain_graph=True);ref,=torch.autograd.grad(expected,z,retain_graph=True)
            torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12);torch.testing.assert_close(g,ref,rtol=1e-11,atol=1e-12)
    atomic_json(root/"inputs_verified.json",dict(large=large,caches=caches))
    return [(t,m,1479) for t in TASKS for m in METHODS]

def main():
    name=sys.argv[1];smoke=name=="preflight"
    root=Path(os.environ["EXPERIMENT_RUN_ROOT"]);base=root.parent
    tasks=preflight(root,base) if smoke else json.loads((HERE/"lanes.json").read_text())[int(name[4:])-1]
    finished=[]
    for t,m,s in tasks:
        run_id=f"{t}_{m}_{s}"
        folder=(root if smoke else base)/"runs"/run_id
        report_metrics(dict(arms_completed=len(finished),seed=s),stage="setup_"+run_id)
        with (root/(run_id+".log")).open("x") as log:
            res=subprocess.run([sys.executable,str(HERE/"worker.py"),t,m,str(s),str(folder),str(base)]+(["--smoke"] if smoke else []),stdout=log,stderr=subprocess.STDOUT)
        if res.returncode:
            print((root/(run_id+".log")).read_text()[-2600:],flush=True)
            raise RuntimeError(f"{run_id} exited with code {res.returncode}")
        obj=json.loads((folder/"result.json").read_text())
        assert (obj["task"],obj["method"],obj["seed"],obj["smoke"])==(t,m,s,smoke)
        assert digest(folder/"best.pt")==obj["selection"]["checkpoint_sha256"]
        finished.append(obj)
        atomic_json(root/"results.json",dict(completed=len(finished),arms=finished))
        report_metrics(dict(arms_completed=len(finished),seed=s),stage="complete_"+run_id)
    if smoke:
        for t in TASKS:
            same=[v for v in finished if v["task"]==t]
            for k in ("initial_sha256","train_inputs_sha256","validation_inputs_sha256","updates"):
                assert len({v[k] for v in same})==1
            assert len(same)==len(METHODS)
    print("completed",len(finished),flush=True)

if __name__=="__main__":
    main()

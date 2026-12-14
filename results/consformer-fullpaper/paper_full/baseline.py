"""Six phase-one CP-SAT cells. Keep unsatisfiable graphs and timeouts in the denominator."""
import os, sys, json, hashlib, time
from collections import Counter
from pathlib import Path
import ortools, torch
from ortools.sat.python import cp_model
from data import inputs,sha_rows
from expmon.reporter import report_metrics, atomic_json


def sudoku(model,board):
    x = [model.new_int_var(1,9,f'c{i}') for i in range(81)]
    for cell,v in zip(x,board.tolist(),strict=True):
        if v: model.add(cell==v)
    groups = [[9*i+j for j in range(9)] for i in range(9)]
    groups += [[9*i+j for i in range(9)] for j in range(9)]
    groups += [[9*(3*r+i)+3*c+j for i in range(3) for j in range(3)] for r in range(3) for c in range(3)]
    for unit in groups: model.add_all_different([x[j] for j in unit])
    return x,lambda z:all(len({z[i] for i in u})==9 for u in groups) and all(not v or v==a for a,v in zip(z,board.tolist()))


def coloring(model,adj,k):
    assert torch.equal(adj.T,adj) and not adj.diagonal().any()
    x=[model.new_int_var(1,k,f'v{i}') for i in range(len(adj))]
    pairs=adj.triu(1).nonzero().tolist()
    for i,j in pairs: model.add(x[i]!=x[j])
    return x,lambda z:all(z[i]!=z[j] for i,j in pairs) and all(1<=v<=k for v in z)


def solve(task,row):
    m=cp_model.CpModel()
    x,verify=sudoku(m,row) if task=='sudoku' else coloring(m,row,int(task[5:]))
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=10.0
    solver.parameters.num_search_workers=6
    status=solver.solve(m)
    assert status!=cp_model.MODEL_INVALID
    values=[]
    if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        values=[solver.value(v) for v in x]
        assert verify(values)
    return solver.status_name(status),solver.wall_time,values


def main(lane):
    torch.set_num_threads(1)
    assert __debug__ and ortools.__version__=='9.14.6206'
    root=Path(os.environ['EXPERIMENT_RUN_ROOT'])
    assert json.loads((root/'storage_preflight.json').read_text())['status']=='passed'
    task,split=lane.split('_')
    rows=inputs(task,'validation' if task=='sudoku' and split=='id' else split,None)
    assert len(rows)==((1000 if split=='id' else 18000) if task=='sudoku' else 1200)
    meta=dict(task=task,split=split,ortools=ortools.__version__,workers=6,input_sha256=sha_rows(rows),
              budget_s=10,job_id=os.environ['EAI_JOB_ID'],total=len(rows))
    atomic_json(root/'runtime.json',meta)
    counts=Counter()
    t=last=time.monotonic()
    raw=root/'outcomes.jsonl'
    with raw.open('x') as f:
        for idx,row in enumerate(rows,1):
            name,seconds,witness=solve(task,row)
            counts[name]+=1
            f.write(json.dumps([idx,name,seconds,witness])+'\n')
            if idx==1 or idx%100==0 or time.monotonic()-last>20:
                f.flush()
                last=time.monotonic()
                report_metrics(dict(arms_completed=0,processed=idx,solved=counts['OPTIMAL']+counts['FEASIBLE']),stage=lane)
    assert sum(counts.values())==len(rows)
    solved=counts['OPTIMAL']+counts['FEASIBLE']
    atomic_json(root/'results.json',dict(**meta,states=dict(counts),solved=solved,accuracy=solved/len(rows),
        elapsed=time.monotonic()-t,verified=True,completed=1,sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
    report_metrics(dict(arms_completed=1,processed=len(rows),solved=solved),stage='finished_'+lane)


if __name__=='__main__':main(sys.argv[1])

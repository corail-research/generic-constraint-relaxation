"""Verified input splits. Test tensors are opened by the scorer only after checkpoint locking."""
import csv
import hashlib
import json
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SAT = Path("/mnt/home/consformer/consformer_20261208_155704/paper/data")
GC = Path("/mnt/home/generic_consformer/paper_graph_inputs_bf0266cd8d")
LARGE = Path("/mnt/home/generic_consformer/paper_inputs_bf0266cd8d/16x16Dataset.csv")
COMPILED = Path("/mnt/home/generic_consformer/gc_gnn_cpmpy_20261209_151950")
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def sha_rows(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest()

def load_tensor(path, meta):
    assert path.stat().st_size==meta["bytes"] and digest(path)==meta["sha256"], path.name
    rows = torch.load(path, map_location="cpu", weights_only=True)
    assert len(rows)==meta["rows"]
    return rows

def prepare_large(folder):
    assert digest(LARGE)=="532e81349263196d2437292b3ee02b176a48c569c251e29a1d8ecf81b9bb352e"
    with LARGE.open() as f:
        rows=[(r["Sudoku"],r["solution"]) for r in csv.DictReader(f)]
    assert len(rows)==3000
    for puzzle,sol in rows:
        assert len(puzzle)==len(sol)==256 and all(a=="0" or a==b for a,b in zip(puzzle,sol))
    test=rows[-150:]
    pool=list(dict.fromkeys(rows[:-150]))
    assert not (set(p for p,_ in pool)&set(p for p,_ in test) or set(s for _,s in pool)&set(s for _,s in test))
    # Group by solution and use a fixed hash ranking. Preserve the benchmark's final 150 rows.
    solutions=sorted({s for _,s in pool},key=lambda s:hashlib.sha256(("gnn16-valid-v1:"+s).encode()).digest())
    valid_solutions=set(solutions[:len(solutions)//10])
    groups={"train":[v for v in pool if v[1] not in valid_solutions],
            "validation":[v for v in pool if v[1] in valid_solutions],"test":test}
    keys={k:{p for p,_ in v} for k,v in groups.items()}
    assert all(len(keys[k])==len(groups[k]) for k in keys)
    assert all(not keys[a]&keys[b] for a,b in (("train","validation"),("train","test"),("validation","test")))
    folder.mkdir(parents=True,exist_ok=False)
    meta={}
    for name,part in groups.items():
        tensor=torch.tensor([[int(x,17) for x in puzzle] for puzzle,_ in part],dtype=torch.uint8)
        file=folder/(name+".pt")
        torch.save(tensor,file)
        meta[file.name]={"rows":len(tensor),"sha256":digest(file),"bytes":file.stat().st_size}
    (folder/"manifest.json").write_text(json.dumps(meta))
    return meta

def inputs(task, split, large, smoke=False):
    if smoke:
        seed={"train":311,"validation":312,"test":313,"ood":314,"id":315}[split]
        gen=torch.Generator().manual_seed(seed)
        if task.startswith("sudoku"):
            b=4 if task=="sudoku16" else 3
            k=b*b
            grid=torch.tensor([1+(r*b+r//b+c)%k for r in range(k) for c in range(k)]).repeat(8,1)
            return grid.masked_fill(torch.rand(grid.shape,generator=gen)<.55,0)
        a=torch.rand((8,9,9),generator=gen).tril(-1)>.6
        return a|a.transpose(1,2)
    spec=json.loads((HERE/"inputs.json").read_text())
    if task=="sudoku16":
        file=large/(split+".pt")
        return load_tensor(file,json.loads((large/"manifest.json").read_text())[file.name]).long()
    if task=="sudoku":
        name={"train":"39_50_train","validation":"39_50_test","ood":"47_64_test"}[split]
        file=SAT/("sudoku_"+name+".pt")
        grid=load_tensor(file,spec[file.name]).reshape(-1,81,9)
        return torch.where(grid.sum(-1)>0,grid.argmax(-1)+1,0)
    k=int(task[5:])
    n=50 if k==5 else 100
    file=GC/f"graphcoloring_{n*(2 if split=='ood' else 1)}_vert_{k}_color_{'train' if split=='train' else 'test'}.pt"
    return load_tensor(file,spec[file.name]).bool()

def partitions(task, large, smoke=False):
    train=inputs(task,"train",large,smoke)
    if task.startswith("color"):
        perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(64031))
        n=2 if smoke else 500
        return train,perm[n:],train[perm[:n]],perm[:n]
    valid=inputs(task,"validation",large,smoke)
    return train,torch.arange(len(train)),valid,None

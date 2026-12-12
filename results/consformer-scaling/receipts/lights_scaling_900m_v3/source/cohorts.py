"""Fresh held-out evaluations for the frozen two-family ConsFormer comparison."""
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
from problems import (COUNTS, SIZES, fingerprint, make_split, orbit, partition,
                      queen_grid, queen_pool, symmetries, toggle_numpy)
from exact_reference import queen_complete
from expmon.reporter import atomic_json

NAMES=("queens10","lights5","lights7")
LIGHT_COUNTS={"lights5":4096,"lights7":2048}

def original_inputs(task):
    seen=set()
    for split in COUNTS:
        _,_,keys=make_split(task,split)
        assert not (seen&keys)
        seen.update(keys)
    return seen

def queen_census():
    n=SIZES["queens"]
    exclude=original_inputs("queens")
    groups={i:set() for i in (4,5,6)}
    for q in queen_pool("test"):
        assert partition(orbit(queen_grid(q)),"witness")=="test"
        for clues,group in groups.items():
            for rows in combinations(range(n),clues):
                x=np.full(n,-1,np.int64)
                idx=list(rows);x[idx]=q[idx]
                key=orbit(queen_grid(x))
                if key not in exclude and partition(key,"queens")=="test":
                    group.add(key)
    rng=np.random.default_rng(996031)
    result=[]
    for group in groups.values():
        for key in sorted(group):
            grid=np.frombuffer(key,np.uint8)[symmetries(n)[rng.integers(8)]].reshape(n,n)
            result.append(np.where(grid.any(1),grid.argmax(1),-1))
    rng.shuffle(result)
    boards=np.stack(result)
    assert all(queen_complete(x) for x in boards)
    return boards,{str(k):len(v) for k,v in groups.items()}

def check_lights(boards,n):
    coords=np.array([divmod(i,n) for i in range(n*n)])
    matrix=(np.abs(coords[:,None,:]-coords).sum(-1)<=1).astype(np.uint8)
    rref=matrix.copy()
    ops=np.eye(len(matrix),dtype=np.uint8)
    piv=[]
    for col in range(len(matrix)):
        r=len(piv)
        choices=np.flatnonzero(rref[r:,col])
        if not len(choices):continue
        i=r+choices[0]
        for a in (rref,ops):a[[r,i]]=a[[i,r]]
        keep=rref[:,col].astype(bool);keep[r]=False
        for a in (rref,ops):a[keep]^=a[r]
        piv.append(col)
    rhs=(boards@ops.T)%2
    assert not rhs[:,len(piv):].any()
    x=np.zeros_like(boards);x[:,piv]=rhs[:,:len(piv)]
    assert np.array_equal((x@matrix.T)%2,boards)
    return len(piv)

def light_boards(name):
    n=int(name.removeprefix("lights"))
    excluded=original_inputs("lights") if n==5 else set()
    seen=set()
    rng=np.random.default_rng(996038+n)
    rows=[]
    while len(rows)<LIGHT_COUNTS[name]:
        pattern=toggle_numpy((rng.random((n,n))<.25).astype(np.uint8))
        if not pattern.any():continue
        key=orbit(pattern)
        if partition(key,"lights")!="test" or key in excluded or key in seen:continue
        seen.add(key)
        rows.append(pattern.reshape(-1))
    boards=np.asarray(rows,np.uint8)
    return boards,{"linear_system_rank":check_lights(boards,n)}

def build(dest):
    dest.mkdir()
    meta={}
    for name in NAMES:
        boards,details=queen_census() if name=="queens10" else light_boards(name)
        boards=boards.astype(np.int64)
        assert len(boards)>512
        np.save(dest/(name+".npy"),boards)
        meta[name]=dict(boards=len(boards),input_sha256=fingerprint(boards),exact_solver_verified=len(boards),details=details)
    atomic_json(dest/"manifest.json",meta)
    return meta

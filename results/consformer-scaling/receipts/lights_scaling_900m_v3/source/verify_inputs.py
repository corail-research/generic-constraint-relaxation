"""Independent audit of the stored benchmark via complete Queens placements and Lights Out row chasing."""
from itertools import product
from pathlib import Path
import json
import os
import numpy as np
import torch
from expmon.reporter import atomic_json, report_metrics
from problems import fingerprint, make_split, Problem, METHODS

ROOT=Path(os.environ["EXPERIMENT_RUN_ROOT"])
CONFIG=json.loads((Path(__file__).parent/"config.json").read_text())
DATA=Path(CONFIG["training_root"])/"inputs"


def canon(board):
    return min(np.rot90(g,k).copy().tobytes() for g in (board,board.T) for k in range(4))


def key(name,x):
    if name!="queens10":
        n=int(name[6:])
        return canon(x.reshape(n,n).astype(np.uint8))
    g=np.zeros((10,10),np.uint8)
    given=np.flatnonzero(x>=0)
    g[given,x[given]]=1
    return canon(g)


def full_queens(q=(),used=frozenset(),plus=frozenset(),minus=frozenset()):
    r=len(q)
    if r==10:
        yield q
    else:
        for col in range(10):
            if col not in used and col+r not in plus and col-r not in minus:
                yield from full_queens((*q,col),used|{col},plus|{col+r},minus|{col-r})


def chase(x,n):
    """Enumerate all first-row press masks, then force every subsequent row."""
    powers=1<<np.arange(n)
    board=x.reshape(-1,n,n)@powers
    mask=(1<<n)-1
    weights=np.array([v.bit_count() for v in range(mask+1)])
    count=np.zeros(len(x),int)
    minimum=np.full(len(x),n*n+1)
    for start in range(mask+1):
        prev=0
        curr=np.full(len(x),start)
        total=weights[curr].copy()
        for i in range(n):
            nxt=(board[:,i]^prev^curr^(curr>>1)^(curr<<1)) & mask
            if i==n-1:
                hit=nxt==0
                count+=hit
                minimum=np.minimum(minimum,np.where(hit,total,n*n+1))
            else:
                total+=weights[nxt]
            prev,curr=curr,nxt
    return count,minimum


def soft_checks(name):
    n=10 if name=="queens10" else int(name[6:])
    p=Problem("queens" if name=="queens10" else "lights",n)
    torch.manual_seed(719141)
    obs=torch.full((5,n),-1) if name=="queens10" else torch.randint(2,(5,n*n))
    fixed, free=p.pack(obs)
    z=torch.randn(fixed.shape,dtype=torch.float64,requires_grad=True)
    soft=torch.where(free[:,:,None],z.softmax(-1),fixed.double())
    if name=="queens10":
        pair=[]
        for i in range(n):
            for j in range(i):
                # Enumerate column values for this pair independently.
                cols=[(a,b) for a,b in product(range(n),repeat=2) if a==b or abs(a-b)==i-j]
                pair.append(sum(soft[:,i,a]*soft[:,j,b] for a,b in cols))
        gen=p.loss(soft,"product")
        independent=torch.stack(pair).mean()/3
    else:
        gen=p.loss(soft,"product_neglog")
        values=[]
        for r,c in np.ndindex(n,n):
            ids=[a*n+b for a,b in ((r,c),(r+1,c),(r-1,c),(r,c+1),(r,c-1)) if 0<=a<n and 0<=b<n]
            probs=sum(torch.stack([soft[:,i,v] for i,v in zip(ids,assignment)]).prod(0)*(obs[:,r*n+c]==sum(assignment)%2)
                      for assignment in product(range(2),repeat=len(ids)))
            values.append(-probs.log())
        independent=torch.stack(values).mean()
    g1,=torch.autograd.grad(gen,z,retain_graph=True)
    g2,=torch.autograd.grad(independent,z,retain_graph=True)
    d=float((gen-independent).abs().detach());gd=float((g1-g2).abs().max())
    assert d<1e-10 and gd<1e-10
    diagnostics={}
    for method in METHODS:
        loss=p.loss(soft,method)
        grad,=torch.autograd.grad(loss,z,retain_graph=True)
        assert torch.isfinite(grad).all() and torch.isfinite(loss)
        diagnostics[method]={"value":float(loss.detach()),"gradient_norm":float(grad.norm())}
    return dict(reference_loss_abs_error=d,reference_max_gradient_error=gd,soft_loss_checks=diagnostics)


def main():
    torch.set_num_threads(2)
    manifest=json.loads((DATA/"manifest.json").read_text())
    allq=np.array(list(full_queens()))
    assert allq.shape==(724,10)
    records=[]
    for name,meta in manifest.items():
        blocked=set()
        if name!="lights7":
            task="queens" if name=="queens10" else "lights"
            for split in ("train","validation","test"):
                old=make_split(task,split)[0].numpy()
                blocked.update(key(name,row) for row in old)
        previous=np.load(Path(CONFIG["scale_inputs"])/(name+".npy"),allow_pickle=False)
        assert fingerprint(previous)==CONFIG["scale_digests"][name]
        blocked.update(key(name,row) for row in previous)
        assert len(blocked)==meta["excluded_historical_orbits"]
        seen=set()
        entries={}
        for split in ("train","validation","test"):
            data=DATA/name/split
            x=np.load(data/"inputs.npy",allow_pickle=False)
            bands=np.load(data/"strata.npy",allow_pickle=False)
            facts=meta["splits"][split]
            assert fingerprint(x)==facts["input_sha256"] and fingerprint(bands)==facts["strata_sha256"]
            keys={key(name,row) for row in x}
            assert len(keys)==len(x) and not keys & (seen|blocked)
            seen.update(keys)
            if name=="queens10":
                assert ((x>=-1)&(x<10)).all()
                count=np.concatenate([((z[:,None,:]<0)|(z[:,None,:]==allq)).all(2).sum(1) for z in np.array_split(x,32)])
                difficulty=(x>=0).sum(1)
            else:
                assert ((x==0)|(x==1)).all()
                n=int(name[6:])
                count,difficulty=chase(x,n)
                assert (count==(4 if n==5 else 1)).all()
            assert (count>0).all()
            expected=np.full(len(x),-1)
            for i,(lo,hi) in enumerate(meta["bands"]):
                expected[(lo<=difficulty)&(difficulty<=hi)]=i
            assert np.array_equal(expected,bands) and np.bincount(expected).tolist()==facts["band_counts"]
            vals,freq=np.unique(count,return_counts=True)
            entries[split]=dict(boards=len(x),unique_orbits=len(keys),verified_difficulty_labels=len(x),
                 histogram_number_of_solutions={int(v):int(f) for v,f in zip(vals,freq)},minimum_difficulty=int(difficulty.min()),
                 maximum_difficulty=int(difficulty.max()),input_sha256=facts["input_sha256"])
        records.append(dict(cohort=name,splits=entries,duplicate_orbits=0,historical_orbits_excluded=len(blocked),
                       discrete_verification="enumerated all 724 complete placements" if name=="queens10" else "enumerated all first-row masks and forced remaining presses",
                       **soft_checks(name)))
        atomic_json(ROOT/"results.json",dict(completed=len(records),arms=records))
        report_metrics(dict(arms_completed=len(records)),stage="verified_"+name)
if __name__=="__main__":
    main()

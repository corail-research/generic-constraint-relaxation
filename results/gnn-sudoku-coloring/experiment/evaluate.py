"""Verified one-trajectory solves and coloring restart solves."""
import json
import torch
from data import digest

@torch.inference_mode()
def restart_score(problem,rows,seed,root,split,emit,smoke):
    """The published graph evaluation uses 64 independent trajectories of 100 steps."""
    attempts,steps=(4,3) if smoke else (64,100)
    batch_size=2 if smoke else 64
    path=root/(split+"_restart_outcomes.jsonl")
    hits=[]
    if path.exists():
        with path.open("rb+") as f:
            while line:=f.readline():
                if not line.endswith(b"\n"):
                    f.seek(-len(line),1);f.truncate();break
                start,items=json.loads(line)
                assert start==len(hits) and len(items)==min(batch_size,len(rows)-start)
                assert all(type(v) is int and 1<=v<=attempts+1 for v in items)
                hits.extend(items)
    for start in range(len(hits),len(rows),batch_size):
        original=rows[start:start+batch_size]
        first=torch.full((len(original),),attempts+1,device=rows.device,dtype=torch.long)
        for a in range(attempts):
            remaining=torch.where(first>attempts)[0]
            if not len(remaining):break
            seed_rng_torch(seed+start*128+a)
            # Generate all starting states in archive order, then select the outstanding graphs.
            # Both objectives see the same initialization on every graph and restart.
            full_batch=problem.prepare(original)
            h,c=problem.initial(full_batch)
            raw=original[remaining]
            s=(h[remaining],c[remaining])
            batch=problem.prepare(raw)
            seen=torch.zeros(len(raw),device=rows.device,dtype=torch.bool)
            witness=torch.zeros(raw.shape[:2],device=rows.device,dtype=torch.long)
            for _ in range(steps):
                p,s=problem.advance(batch,s)
                new=(problem.violations(p,batch)==0)&~seen
                witness=torch.where(new[:,None],p.argmax(-1),witness)
                seen|=new
            if seen.any():
                problem.verify(witness[seen],raw[seen])
                first[remaining[seen]]=a+1
        additions=first.tolist()
        with path.open("a") as f:f.write(json.dumps([start,additions])+"\n")
        hits+=additions
        emit(split+"_restarts",len(hits),sum(v<=attempts for v in hits))
    emit(split+"_restarts",len(hits),sum(v<=attempts for v in hits))
    return dict(total=len(hits),attempts=attempts,steps_per_attempt=steps,
                by_restart={r:sum(v<=r for v in hits) for r in sorted({1,4,16,attempts}) if r<=attempts},
                outcomes_sha256=digest(path))


def seed_rng_torch(seed):
    torch.manual_seed(seed)


@torch.no_grad()
def score(problem,rows,cap,seed,root,split,emit):
    problem.net.eval()
    budgets=sorted(b for b in {1,10,25,100,200,500,1000,cap} if b<=cap)
    path=root/(split+"_outcomes.jsonl")
    hits=[]
    if path.is_file():
        with path.open("rb+") as stream:
            while line:=stream.readline():
                if not line.endswith(b"\n"):
                    stream.seek(-len(line),1);stream.truncate();break
                start,values=json.loads(line)
                assert start==len(hits) and len(values)==min(128,len(rows)-start)
                assert all(type(x) is int and 1<=x<=cap+1 for x in values)
                hits.extend(values)
    for start in range(len(hits),len(rows),128):
        raw=rows[start:start+128];seed_rng_torch(seed+start)
        batch=problem.prepare(raw);s=problem.initial(batch)
        first=torch.full((len(raw),),cap+1,device=rows.device,dtype=torch.long)
        witnesses=torch.zeros(raw.shape[:2],device=rows.device,dtype=torch.long)
        for step in range(1,cap+1):
            p,s=problem.advance(batch,s)
            v=problem.violations(p,batch)
            new=(v==0)&(first>cap)
            first=torch.where(new,step,first)
            witnesses=torch.where(new[:,None],p.argmax(-1),witnesses)
            if step%25==0 and (first<=cap).all(): break
        solved=first<=cap
        if solved.any(): problem.verify(witnesses[solved],raw[solved])
        additions=first.tolist()
        with path.open("a") as stream: stream.write(json.dumps([start,additions])+"\n")
        hits+=additions
        emit(split,len(hits),sum(v<=cap for v in hits))
    emit(split,len(hits),sum(v<=cap for v in hits))
    return dict(total=len(hits),by_step={b:sum(v<=b for v in hits) for b in budgets},outcomes_sha256=digest(path))



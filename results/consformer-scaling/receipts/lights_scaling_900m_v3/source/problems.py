"""Satisfiable N-Queens Completion and binary Lights Out with symmetry-disjoint splits."""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

here = Path(__file__).resolve().parent
if (here / "fork").is_dir():
    sys.path.insert(0, str(here / "fork"))
import cpmpy as cp
from cpmpy.consformer.benchmark.validate import build_instance
from cpmpy.consformer.model.criterion import build_augmented_predictions_batched, calculate_parallel_loss

METHODS = ("dedicated", "godel", "lukasiewicz", "product", "product_neglog")
RELAX = {"godel": (0, False), "lukasiewicz": (1, False), "product": (2, False), "product_neglog": (2, True)}
SIZES = {"queens": 10, "lights": 5}
COUNTS = {"train": 2048, "validation": 256, "test": 512}


def fingerprint(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@lru_cache(None)
def symmetries(n):
    cells = np.arange(n*n).reshape(n,n)
    return np.array([np.rot90(view,k).reshape(-1) for view in (cells,cells.T) for k in range(4)])


def orbit(board):
    return min(row.tobytes() for row in board.ravel()[symmetries(len(board))])


def partition(key, name):
    bucket = int.from_bytes(sha256(name.encode()+key).digest()[:4],"big") % 10
    return "train" if bucket < 6 else "validation" if bucket < 8 else "test"


def queen_grid(columns):
    n = len(columns)
    grid = np.zeros((n,n), np.uint8)
    rows = np.flatnonzero(columns>=0)
    grid[rows, columns[rows]] = 1
    return grid


@lru_cache(None)
def queen_pool(split):
    n = SIZES["queens"]
    full = (1<<n)-1
    pool = []
    def search(prefix, columns, down, up):
        if len(prefix)==n:
            solution = np.array(prefix, np.int64)
            if partition(orbit(queen_grid(solution)), "witness")==split:
                pool.append(solution)
            return
        avail = full & ~(columns|down|up)
        while avail:
            bit = avail & -avail
            avail ^= bit
            search(prefix+[bit.bit_length()-1], columns|bit, (down|bit)<<1, (up|bit)>>1)
    search([],0,0,0)
    assert pool
    return pool


def toggle_numpy(press):
    lights = press.copy()
    lights[1:] ^= press[:-1]
    lights[:-1] ^= press[1:]
    lights[:,1:] ^= press[:,:-1]
    lights[:,:-1] ^= press[:,1:]
    return lights


def make_split(task, split, count=None):
    n = SIZES[task]
    count = COUNTS[split] if count is None else count
    rng = np.random.default_rng(20261210 + 1381*list(COUNTS).index(split) + 2507*(task=="lights"))
    observed, witnesses, seen = [], [], set()
    while len(observed)<count:
        if task=="queens":
            pool = queen_pool(split)
            solution = pool[rng.integers(len(pool))]
            puzzle = np.full(n,-1,np.int64)
            clues=rng.choice(n,size=rng.integers(4,7),replace=False)
            puzzle[clues]=solution[clues]
            board=queen_grid(puzzle)
        else:
            solution = (rng.random((n,n))<0.25).astype(np.uint8)
            board = toggle_numpy(solution)
            if not board.any():continue
            puzzle, solution = board.reshape(-1), solution.reshape(-1)
        key=orbit(board)
        if partition(key, task)!=split or key in seen:continue
        seen.add(key)
        observed.append(puzzle)
        witnesses.append(solution)
    values=np.asarray(observed,np.int64)
    return torch.from_numpy(values),torch.tensor(np.asarray(witnesses),dtype=torch.long),seen


class Problem:
    def __init__(self,task,size=None):
        self.task=task
        self.n=n=SIZES[task] if size is None else size
        self.cache={}
        if task=="queens":
            q=cp.intvar(0,n-1,shape=n,name="q")
            constraints=[cp.AllDifferent(q), cp.AllDifferent([q[i]+i for i in range(n)]),
                         cp.AllDifferent([q[i]+n-1-i for i in range(n)])]
            variables=list(q)
            self.k=n
            self.left,self.right=torch.tensor(list(combinations(range(n),2))).T
            col=torch.arange(n)
            diff=(col[:,None]-col).abs()
            self.attacks=((diff==0)|(diff==((self.right-self.left)[:,None,None]))).float()
        else:
            q=cp.boolvar(shape=n*n,name="a_press")
            y=cp.boolvar(shape=n*n,name="b_light")
            self.groups=[]
            constraints=[]
            for r in range(n):
                for c in range(n):
                    ids=[a*n+b for a,b in ((r,c),(r-1,c),(r+1,c),(r,c-1),(r,c+1)) if 0<=a<n and 0<=b<n]
                    self.groups.append(ids)
                    constraints.append(cp.Xor([q[i] for i in ids])==y[r*n+c])
            variables=[*q,*y]
            self.k=2
            self.padded=torch.tensor([g+[n*n]*(5-len(g)) for g in self.groups])
        self.inst=build_instance("AllDifferent (decomposed)",constraints)
        assert [v.name for v in self.inst.var_list]==[v.name for v in variables]
        assert not self.inst.global_cons and self.inst.merged_domain_min==0 and self.inst.merged_domain_size==self.k
        self.graph=self.inst.base_global_adj_matrix.bool()
        self.terms=sum(len(e["lhs"]) for groups in self.inst.edges.values() for e in groups.values())
        assert self.terms==(3*n*(n-1)//2 if task=="queens" else n*n)
        self.geometry=dict(variables=len(variables),constraints=self.terms,auxiliary_layers=len(self.inst.builder_ops),
                           int_rows=self.inst.n_int_rows,boolean_aux_columns=self.inst.n_bool_cols)

    def pack(self,observed):
        if self.task=="queens": values=observed
        else:values=torch.cat([torch.full_like(observed,-1),observed],1)
        return F.one_hot(values.clamp_min(0),self.k).float(),values<0

    def start(self,observed):
        fixed,free=self.pack(observed)
        return torch.where(free[:,:,None],torch.rand_like(fixed).softmax(-1),fixed),free

    def hard_state(self,obs,solution):
        values=solution if self.task=="queens" else torch.cat([solution,obs],1)
        return F.one_hot(values,self.k).float()

    def loss(self,p,method):
        if method!="dedicated":
            dim,log=RELAX[method]
            aug=build_augmented_predictions_batched(p.unsqueeze(0),[self.inst],dim,True,cache=self.cache)
            return calculate_parallel_loss(aug,[self.inst],dim,cache=self.cache,log_loss=log)/(len(p)*self.terms)
        if self.task=="queens":
            collision=((p[:,self.left].unsqueeze(-1)*p[:,self.right].unsqueeze(-2))*self.attacks).sum((-1,-2))
            success=1-collision
        else:
            count=self.n**2
            # E[(-1)^parity] is the product of the independent switch expectations.
            spins=F.pad(1-2*p[:,:count,1],(0,1),value=1)
            expected=spins[:,self.padded].prod(-1)
            target=1-2*p[:,count:,1]
            success=(1+expected*target)/2
        return -success.clamp_min(1e-6).log().mean()

    def violations(self,state,obs):
        n=self.n
        values=state.argmax(-1)
        if self.task=="queens":
            assert torch.all((values==obs)|(obs<0))
            d=(values[:,self.left]-values[:,self.right]).abs()
            return ((d==0)|(d==self.right-self.left)).sum(-1)
        grid=values[:,:n*n].reshape(-1,n,n)
        assert torch.equal(values[:,n*n:],obs)
        effect=grid.clone()
        effect[:,1:]^=grid[:,:-1]
        effect[:,:-1]^=grid[:,1:]
        effect[:,:,1:]^=grid[:,:,:-1]
        effect[:,:,:-1]^=grid[:,:,1:]
        return (effect.flatten(1)!=obs).sum(1)

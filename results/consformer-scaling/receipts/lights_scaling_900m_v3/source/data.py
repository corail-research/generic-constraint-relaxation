"""Construct one immutable, difficulty-stratified train/validation/test benchmark on the remote mount."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from problems import fingerprint, make_split, orbit, partition, queen_grid, queen_pool, symmetries
from exact_reference import queen_complete
from expmon.reporter import atomic_json

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
COHORTS = ("queens10", "lights5", "lights7")
QUEENS = ((2730, 2731, 2731), (342, 341, 341), (342, 341, 341))
LIGHTS = ((512, 4096, 14336, 13824), (128, 256, 384, 256), (128, 512, 704, 704))
BANDS = {"queens10": [(4,4), (5,5), (6,6)],
         "lights5": [(1,4), (5,6), (7,9), (10,25)],
         "lights7": [(1,5), (6,10), (11,15), (16,49)]}


def historical(name, config):
    n = 10 if name == "queens10" else int(name[6:])
    task = "queens" if name == "queens10" else "lights"
    seen = set()
    if name != "lights7":
        for split in SPLITS:
            seen.update(make_split(task, split)[2])
    boards = np.load(Path(config["scale_inputs"])/(name+".npy"), allow_pickle=False)
    assert fingerprint(boards) == config["scale_digests"][name]
    for row in boards:
        seen.add(orbit(queen_grid(row) if task == "queens" else row.reshape(n,n).astype(np.uint8)))
    return seen


def queens(split, excluded, quotas, rng):
    placements = {orbit(queen_grid(q)): q for q in queen_pool(split)}
    groups = [set() for _ in quotas]
    for q in placements.values():
        for i, clues in enumerate((4,5,6)):
            for given in combinations(range(10), clues):
                row = np.full(10, -1)
                idx = list(given)
                row[idx] = q[idx]
                key = orbit(queen_grid(row))
                if key not in excluded and partition(key,"prospective-queens-v1") == split:
                    groups[i].add(key)
    boards, strata = [], []
    for i, (options, count) in enumerate(zip(groups, quotas)):
        assert len(options) >= count, (split,i,len(options),count)
        keys = sorted(options)
        for j in rng.choice(len(keys), count, replace=False):
            grid = np.frombuffer(keys[j], np.uint8)[symmetries(10)[rng.integers(8)]].reshape(10,10)
            row = np.where(grid.any(1), grid.argmax(1), -1)
            assert queen_complete(row)
            boards.append(row)
            strata.append(i)
    return boards, strata, dict(eligible_by_band=[len(g) for g in groups], generating_solution_orbits=len(placements))


class ParityOracle:
    def __init__(self,n):
        xy = np.array(list(np.ndindex(n,n)))
        self.matrix = (np.abs(xy[:,None]-xy[None,:]).sum(-1)<=1).astype(np.uint8)
        a = self.matrix.copy()
        count = len(a)
        self.ops = np.eye(count,dtype=np.uint8)
        piv = []
        for col in range(count):
            r = len(piv)
            choices = np.flatnonzero(a[r:,col])
            if not len(choices):
                continue
            j = r+choices[0]
            for arr in (a,self.ops):
                arr[[r,j]] = arr[[j,r]]
            update = a[:,col].astype(bool)
            update[r] = False
            for arr in (a,self.ops):
                arr[update] ^= arr[r]
            piv.append(col)
        self.piv = piv
        free = np.array(sorted(set(range(count))-set(piv)),dtype=int)
        self.kernel = []
        for bits in range(1<<len(free)):
            vec = np.zeros(count,np.uint8)
            vec[free] = [(bits>>j)&1 for j in range(len(free))]
            vec[piv] = a[:len(piv),free] @ vec[free] % 2
            assert not (self.matrix @ vec % 2).any()
            self.kernel.append(vec)

    def minimum_weights(self,boards):
        rhs = (boards @ self.ops.T) % 2
        assert not rhs[:,len(self.piv):].any()
        solution = np.zeros_like(boards)
        solution[:,self.piv] = rhs[:,:len(self.piv)]
        assert np.array_equal(solution @ self.matrix.T % 2, boards)
        return np.minimum.reduce([(solution ^ k).sum(1) for k in self.kernel])


def lights(name,split,excluded,quotas,rng):
    n = int(name[6:])
    oracle = ParityOracle(n)
    rows, strata, selected = [], [], set()
    for i, (limits, count) in enumerate(zip(BANDS[name],quotas)):
        lo, hi = limits
        hi = min(hi,14 if n==5 else 23)
        picked, proposals = 0, 0
        while picked<count:
            proposals += 512
            if proposals > 2500000:
                raise RuntimeError(f"Insufficient {name} {split} band {limits}: {picked}/{count}")
            # Uniformly choose the proposed press count in the requested range.
            # Classify the resulting board with the exact minimum over all solutions.
            counts = rng.integers(lo,hi+1,size=512)
            ordering = rng.random((512,n*n)).argsort(axis=1).argsort(axis=1)
            presses = (ordering < counts[:,None]).astype(np.uint8)
            g = presses.reshape(-1,n,n)
            on = g.copy()
            on[:,1:] ^= g[:,:-1]
            on[:,:-1] ^= g[:,1:]
            on[:,:,1:] ^= g[:,:,:-1]
            on[:,:,:-1] ^= g[:,:,1:]
            weights = oracle.minimum_weights(on.reshape(-1,n*n))
            for board,weight in zip(on,weights):
                if weight < lo or weight > limits[1]:
                    continue
                key = orbit(board)
                if key in selected or key in excluded or partition(key,"prospective-"+name+"-v1") != split:
                    continue
                selected.add(key)
                rows.append(board.reshape(-1))
                strata.append(i)
                picked += 1
                if picked==count:
                    break
    return rows, strata, dict(gf2_rank=len(oracle.piv),solutions_per_solvable_board=len(oracle.kernel))


def build(dest):
    config = json.loads((HERE/"config.json").read_text())
    dest.mkdir()
    manifest = {}
    for index,name in enumerate(COHORTS):
        excluded = historical(name,config)
        checked = set()
        family = {"excluded_historical_orbits":len(excluded),"bands":BANDS[name],"splits":{}}
        for s,split in enumerate(SPLITS):
            rng = np.random.default_rng(690127+index*100+s)
            quotas = (QUEENS if name=="queens10" else LIGHTS)[s]
            if name=="queens10":
                rows,labels,details = queens(split,excluded,quotas,rng)
                keys = {orbit(queen_grid(row)) for row in rows}
            else:
                rows,labels,details = lights(name,split,excluded,quotas,rng)
                n=int(name[6:])
                keys = {orbit(row.reshape(n,n)) for row in rows}
            assert len(rows)==len(keys)==sum(quotas) and not (keys & (checked|excluded))
            checked.update(keys)
            order=rng.permutation(len(rows))
            x=np.array(rows,np.int64)[order]
            y=np.array(labels,np.int64)[order]
            assert np.array_equal(np.bincount(y),quotas)
            d=dest/name/split
            d.mkdir(parents=True)
            np.save(d/"inputs.npy",x)
            np.save(d/"strata.npy",y)
            record=dict(count=len(x),input_sha256=fingerprint(x),strata_sha256=fingerprint(y),band_counts=list(quotas),
                        independently_solved=len(x),unique_orbits=len(keys),historical_overlap=0,**details)
            family["splits"][split]=record
        family["cross_split_orbit_overlap"]=0
        manifest[name]=family
    atomic_json(dest/"manifest.json",manifest)
    return manifest

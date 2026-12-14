"""All experimental cells in the active part of the attached manuscript."""
import itertools
SEEDS=range(1479,1484)
BASES=('original','dedicated','product','lukasiewicz','godel')
EXTRA=(('golfers',3),('magic',4),('magic',7),('interval',3),('interval',4),
       ('nonogram',3),('nonogram',4),('nonogram',5),('minesweeper',4),('minesweeper',5),('minesweeper',6))
PHASE1=('sudoku','color5','color10')
WIDTH=128


def config(task,size,method,nll,seed):
    grid=task in ('minesweeper','nonogram')
    layers=7 if task in ('color10','sudoku') else 4
    epochs=5000 if task in PHASE1 else 1000 if grid else 2000
    rpe='no' if task=='sudoku' else 'mask' if task in ('color5','color10','interval') else 'learned'
    return dict(task=task,size=size,method=method,nll=nll,seed=seed,phase=1 if task in PHASE1 else 2,
        tag=f"{task}_{size}_{method}_{'nll' if nll else 'standard'}_{seed}",batch=512,epochs=epochs,
        layers=layers,width=WIDTH,heads=3,ape=2 if task=='sudoku' else 1,domain='basic' if grid else 'no',
        rho=.3 if task.startswith('color') else .5,rpe=rpe,lr=1e-4,dropout=.1,
        iterations={'color5':2300,'color10':1450}.get(task,2000),test_count=500 if task not in PHASE1 else None,
        train_count=4096 if grid else (9000 if task=='sudoku' else 8500) if task in PHASE1 else 512)


def settings():
    a=[(t,n,m,l) for t,n in zip(PHASE1,(9,5,10)) for l in (False,True) for m in BASES if not l or m not in BASES[:2]]
    b=[(t,n,m,l) for t,n in EXTRA for l in ((True,False) if t=='golfers' else (True,)) for m in ('lukasiewicz','product')]
    assert len(a)==len(b)==24
    return a,b


def plan():
    a,b=settings()
    # Twenty cases per single-GPU worker. Rotate the method, task and seed so all tasks advance.
    lanes=[[] for _ in range(12)]
    for s,seed in enumerate(SEEDS):
        for j in range(2):
            for i in range(12):
                ix=(i+3*s+5*j)%12
                t,n,m,l=a[8*(ix%3)+2*(ix//3)+j]
                lanes[i].append(config(t,n,m,l,seed))
                lanes[i].append(config(*b[2*ix+j],seed))
    runs=sum(lanes,[])
    assert len(runs)==len({c['tag'] for c in runs})==240
    assert {c['tag'] for c in runs}=={config(*spec,s)['tag'] for spec in a+b for s in SEEDS}
    return lanes

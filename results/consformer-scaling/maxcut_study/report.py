"""Refresh compact remote status and summarize complete GSET evaluations, paired by training seed."""
import csv
import fcntl
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

WORK=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(WORK),str(WORK/'new_classes')]
from launch import atomic_json
from observe_study import compact
from review import observe_job

REC=WORK/'receipts/maxcut_standard_nll_v1'
META=json.loads((REC/'source/benchmark.json').read_text())
PLAN=json.loads((REC/'plan.json').read_text())
GROUPS={'GSETS_800':'800','GSETS_1k':'1,000','GSETS_2k':'2,000','GSETS_3k':'≥3,000'}
PAPER_GAPS = (0.31, 0.34, 0.43, 1.27)


def refresh_lane(path):
    name=path.name.removesuffix('_job.json')
    prefix=PLAN['base'].removeprefix('/mnt/home')+'/'+name
    try:
        state=observe_job(path,REC,name)
        local=REC/(name+'_results.json')
        if state['state']=='RUNNING':
            latest=compact(prefix,'results.json')
            if latest is not None:atomic_json(local,latest)
    except Exception as err:
        state=dict(arm=name,state='observation unavailable',error=str(err)[:300])
    return state


def csv_file(name,fields,rows):
    path=REC/name
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def report():
    with ThreadPoolExecutor(4) as pool:
        states=list(pool.map(refresh_lane,sorted(REC.glob('lane*_job.json'))))
    wrote=datetime.now(timezone.utc).isoformat(timespec='seconds')
    atomic_json(REC/'observation.json',dict(timestamp=wrote,lanes=states))
    by_seed={}
    cuts=[]
    seeds=[]
    heads={}
    for i,lane in enumerate(PLAN['lanes'],1):
        path=REC/f'lane{i}_results.json'
        if not path.exists():continue
        runs=json.loads(path.read_text())['runs']
        assert len(runs)<=len(lane)
        for expect,item in zip(lane,runs):
            m,f,s=expect
            assert [item[k] for k in ('method','form','seed')]==expect
            assert set(item['gset'])==set(META) and item['epochs']==5000 and item['epoch'] in range(10,5001,10)
            assert heads.setdefault(s,item['initial_head_sha256'])==item['initial_head_sha256']
            for name,cut in item['gset'].items():
                ref=META[name]
                assert type(cut) is int and cut>=0
                cuts.append(dict(method=m,loss=f,seed=s,graph=name,size_group=GROUPS[ref['group']],cut=cut,
                                 best_known=ref['bks'],gap_pct=100*(ref['bks']-cut)/ref['bks'],selected_epoch=item['epoch']))
            for group,label in GROUPS.items():
                members=[g for g in META if META[g]['group']==group]
                refs=[META[g]['bks'] for g in members]
                vals=[item['gset'][g] for g in members]
                gap=100*(sum(refs)-sum(vals))/sum(refs)
                by_seed[m,f,s,group]=gap
                seeds.append(dict(method=m,loss=f,seed=s,size_group=label,graphs=len(vals),gap_pct=gap,
                                  mean_graph_gap_pct=mean(100*(b-c)/b for b,c in zip(refs,vals)),
                                  selected_epoch=item['epoch'],checkpoint_sha256=item['sha256']))
    csv_file('gset_per_graph.csv',['method','loss','seed','graph','size_group','cut','best_known','gap_pct','selected_epoch'],cuts)
    csv_file('gset_per_seed.csv',['method','loss','seed','size_group','graphs','gap_pct','mean_graph_gap_pct','selected_epoch','checkpoint_sha256'],seeds)
    summary=[]
    for method in ('godel','lukasiewicz','product'):
        for group,label in GROUPS.items():
            for form in ('standard','nll','nll_minus_standard'):
                vals=[]
                for seed in PLAN['seeds']:
                    if form=='nll_minus_standard':
                        a,b=[by_seed.get((method,k,seed,group)) for k in ('standard','nll')]
                        if a is not None and b is not None:vals.append(b-a)
                    elif (method,form,seed,group) in by_seed:vals.append(by_seed[method,form,seed,group])
                summary.append(dict(method=method,loss=form,size_group=label,n=len(vals),mean=mean(vals) if vals else None,
                                    sample_sd=stdev(vals) if len(vals)>1 else None))
    csv_file('summary.csv',list(summary[0]),summary)
    completed=len(cuts)//35
    lines=['# MaxCut with standard and NLL losses','',f'Updated {wrote}. {completed}/30 trained models have a full 35-graph evaluation.','',
           'Each of the three CPMpy relaxations uses five matched training seeds and two objectives. The primary score is the percentage gap between the group mean best-known cut and group mean achieved cut. Lower is better. The per-seed CSV also gives the mean of the graph-level percentage gaps.','',
           'The split contains 9,000 training graphs and 1,000 graphs used only for checkpoint selection. Selection minimizes each run’s ten-step validation loss every ten epochs. GSET opens after the selected checkpoint is locked. All 35 archived GSET graphs have unit weights. Each evaluation uses 20 simultaneous starts for 180 seconds on one H100.','',
           '| Worker | Scheduler | Stage | Latest epoch |','|---|---|---|---:|']
    for state in states:
        lines.append('| {} | {} | {} | {} |'.format(state['arm'],state['state'],state.get('stage','—'),state.get('metrics',{}).get('epoch','—')))
    lines += ['', 'The published ConsFormer reference below is from Table 4. The paper gives one value per group. Its Table 9 mean absolute gaps, divided by the corresponding group mean best-known cuts, reproduce all four values after rounding. [Xu et al., ICML 2025](https://proceedings.mlr.press/v267/xu25q.html)', '',
              '| Source | 800 vertices | 1,000 vertices | 2,000 vertices | ≥3,000 vertices |',
              '|---|---:|---:|---:|---:|',
              '| Published ConsFormer gap | ' + ' | '.join(f'{v:.2f}%' for v in PAPER_GAPS) + ' |']
    if completed:
        lines+=['','Values below give the mean ± sample standard deviation across the indicated seeds. Negative paired differences favor NLL.','','| Relaxation | Vertices | Standard gap (%) | NLL gap (%) | Paired NLL − standard (pp) |','|---|---|---:|---:|---:|']
        def fmt(row):
            return 'Pending' if not row['n'] else (f"{row['mean']:.3f} ± {row['sample_sd']:.3f}" if row['sample_sd'] is not None else f"{row['mean']:.3f}")+f" (n={row['n']})"
        for i in range(0,len(summary),3):
            m,labels=summary[i]['method'],summary[i]['size_group']
            lines.append(f'| {m} | {labels} | '+' | '.join(fmt(r) for r in summary[i:i+3])+' |')
    lines+=['','[Per-graph scores](gset_per_graph.csv) · [Per-seed scores](gset_per_seed.csv) · [Summary and paired differences](summary.csv) · [Scheduler and application status](observation.json) · [Run configuration](plan.json)','',
            'Paper settings are from [Xu et al., ICML 2025](https://proceedings.mlr.press/v267/xu25q.html). The test graphs and best-known reference values come from the [authors’ evaluation code](https://github.com/khalil-research/ConsFormer/blob/1479d0e1c01666d5ed395e0071a367aca536788c/analysis.py).','',
            f'Checkpoints, cut assignments, and detailed evaluation records are on snow.home.leo_boisvert under `{PLAN["base"]}`.']
    temp=REC/'REPORT.md.tmp'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(REC/'REPORT.md')
    if completed == sum(map(len, PLAN['lanes'])) and all(r['state'] == 'SUCCEEDED' for r in states):
        atomic_json(REC/'report_complete.json', dict(timestamp=wrote, models=completed, graphs=len(cuts)))
    print(wrote,dict(Counter(r['state'] for r in states)),completed,flush=True)

if __name__=='__main__':
    with (REC/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if '--scheduled' not in sys.argv or not (REC/'report_complete.json').exists():
            report()

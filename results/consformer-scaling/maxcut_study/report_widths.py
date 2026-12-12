"""Render pilot-only summaries from the independently checked immutable lane results."""
from datetime import datetime,timezone
from itertools import product
from statistics import mean,stdev
import csv
from audit_widths import AUDIT, REC, read, sha, canonical
from width_plan import validate, WIDTHS, GRAPHS, METHODS, FORMS, SEEDS, OUTPUT

NAMES={'godel':'Gödel','lukasiewicz':'Łukasiewicz','product':'Product'}
SEED=SEEDS['pilot']


def save(name,rows):
    path=REC/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def stats(row,field,vals):
    row[field]=mean(vals)
    row[field+'_sd']=stdev(vals)


def format_stat(row,field):
    return f"{row[field]:.3f} ± {row[field+'_sd']:.3f}"


def collect():
    proof=read(REC/'audit_verified.json')
    assert proof['job']['state']=='SUCCEEDED' and proof['results']['audit_input_sha256']==sha(AUDIT/'source/audit_input.json')
    spec=read(REC/'source/sweep.json')
    validate(spec,'pilot')
    audit=read(AUDIT/'source/audit_input.json')
    plan=read(REC/'plan.json')
    assert audit['plan']==plan and sha(REC/'release.tar.gz')==plan['sha256']
    iteration=proof['results']['iterations']
    input_graphs={g['graph']:g for g in spec['graphs']}
    models={}
    per_graph=[]
    seeds=[]
    for i,(cases,verified) in enumerate(zip(plan['lanes'],audit['jobs'],strict=True),1):
        results=read(REC/f'lane{i}_results.json')
        assert canonical(results)==verified['digest']
        for case,item in zip(cases,results['runs'],strict=True):
            w,m,f,s=(item[k] for k in ('width','method','form','seed'))
            assert item['task_id']==case['task_id'] and (w,m,f,s) not in models
            assert item['parameters']==WIDTHS[w] and item['epochs']==5000
            assert set(item['graphs'])==set(GRAPHS)
            checkpoint=case.get('checkpoint',plan['base']+f"/lane{i}/"+case['task_id']+'/best.pt')
            key=dict(width=w,parameters=WIDTHS[w],method=m,loss=f,seed=s)
            entries=[]
            for g in GRAPHS:
                graph=item['graphs'][g]
                bks=input_graphs[g]['best_known']
                r=dict(**key,graph=g,vertices=input_graphs[g]['vertices'],best_known=bks,cut=graph['cut'],
                       gap_pct=100*(bks-graph['cut'])/bks,steps_180s=graph['steps'],solver_seed=graph['graph_seed'])
                for k in iteration:r[f'cut_{k}']=graph['at_step'][str(k)]
                entries.append(r)
                per_graph.append(r)
            total=sum(x['best_known'] for x in entries)
            assert total==98296
            cut=sum(x['cut'] for x in entries)
            gap=100*(total-cut)/total
            assert abs(gap-item['gap_pct'])<1e-10
            seeded=dict(**key,total_cut=cut,best_known=total,gap_pct=gap,mean_steps=mean(x['steps_180s'] for x in entries))
            for k in iteration:
                seeded[f'gap_pct_{k}']=100*(total-sum(x[f'cut_{k}'] for x in entries))/total
            assert seeded[f'gap_pct_{iteration[-1]}']>=gap
            seeded.update(epoch=item['epoch'],validation_loss=item['validation_loss'],
                          training_seconds='' if w==128 else item['train_or_load_seconds'],
                          primary_source=spec['parent'] if w==128 else plan['campaign'],
                          checkpoint=checkpoint,sha256=item['checkpoint_sha256'],pilot_job_id=verified['id'])
            seeds.append(seeded)
            models[w,m,f,s]=seeded
    assert set(models)==set(product(WIDTHS,METHODS,FORMS,SEED)) and len(per_graph)==480
    assert len({r['checkpoint'] for r in seeds})==60
    summary={}
    for w,m in product(WIDTHS,METHODS):
        row=dict(width=w,parameters=WIDTHS[w],method=m,n=2)
        for metric in ['gap_pct',*[f'gap_pct_{k}' for k in iteration],'mean_steps']:
            a,b=([models[w,m,f,s][metric] for s in SEED] for f in FORMS)
            stats(row,'standard_'+metric,a)
            stats(row,'nll_'+metric,b)
            stats(row,'nll_minus_standard_'+metric,[y-x for x,y in zip(a,b)])
        summary[w,m]=row
    graph_summary=[]
    for w,m,g in product(WIDTHS,METHODS,GRAPHS):
        data=sorted([r for r in per_graph if r['width']==w and r['method']==m and r['graph']==g],key=lambda x:x['seed'])
        row=dict(width=w,parameters=WIDTHS[w],method=m,graph=g,vertices=data[0]['vertices'],best_known=data[0]['best_known'])
        for metric in ['cut','gap_pct','steps_180s',*[f'cut_{k}' for k in iteration]]:
            for f in FORMS:stats(row,f+'_'+metric,[x[metric] for x in data if x['loss']==f])
        graph_summary.append(row)
    save('per_graph.csv',sorted(per_graph,key=lambda x:(x['width'],x['method'],x['loss'],x['seed'],x['graph'])))
    save('per_seed.csv',[models[k] for k in sorted(models)])
    save('summary.csv',list(summary.values()))
    save('per_graph_summary.csv',graph_summary)
    return models,summary,graph_summary,iteration,proof


def main():
    models,summary,graphs,iterations,proof=collect()
    best=min(summary.values(),key=lambda r:r['standard_gap_pct'])
    lowest=min(summary.values(),key=lambda r:r['nll_gap_pct'])
    g70=min((r for r in graphs if r['graph']=='G70'),key=lambda r:r['standard_gap_pct'])
    benchmark=read(REC/'benchmark_results.json')
    width232=models[232,'godel','nll',1479]
    g70_best=max((x['graphs']['G70']['cut'], x['width'],x['method'], x['form'],x['seed'])
                 for i in range(1,25) for x in read(REC/f'lane{i}_results.json')['runs'])
    paired=[models[408,'lukasiewicz','standard',s]['gap_pct']-models[128,'lukasiewicz','standard',s]['gap_pct'] for s in SEED]
    n=sum(r['nll_minus_standard_gap_pct']>0 for r in summary.values())
    ts=datetime.now(timezone.utc).isoformat(timespec='minutes')
    lines=['# ConsFormer on the eight largest GSET graphs','',
           f'Verified {ts} · YUL201 · 60 models · 480 timed cuts · {proof["results"]["counts"]["fixed_cuts"]:,} fixed-iteration cuts','',
           f'The lowest mean standard gap was **{format_stat(best,"standard_gap_pct")}%** with {NAMES[best["method"]]} at width {best["width"]}. The lowest mean negative-log gap was {format_stat(lowest,"nll_gap_pct")}% with {NAMES[lowest["method"]]} at width {lowest["width"]}. Standard had a smaller mean gap in {n} of 15 comparisons. Two seeds give pilot estimates.','',
           'All gaps use the authors’ reference cuts. For each seed the group gap is 100 × (98,296 − sum of eight cuts) / 98,296. Lower is better. Each ± is the sample standard deviation over training seeds 1479 and 1480. Paired changes subtract the standard gap from the negative-log gap at the same width, method and seed.','',
           f'For standard Łukasiewicz the mean gap changed by {mean(paired):+.3f} percentage points from width 128 to 408. The changes for seeds 1479 and 1480 were {paired[0]:+.3f} and {paired[1]:+.3f} points. All three standard methods had higher gaps at width 232 than at 128. The pattern is nonmonotonic.','',
           '## Timed results','',
           '| Width | Parameters | Method | Standard gap (%) | NLL gap (%) | Paired change (pp) |',
           '|---:|---:|---|---:|---:|---:|']
    for (w,m),r in summary.items():
        lines.append(f'| {w} | {WIDTHS[w]:,} | {NAMES[m]} | '+ ' | '.join(format_stat(r,k+'_gap_pct') for k in ['standard','nll','nll_minus_standard'])+' |')
    lines+=['','## Solver iterations and throughput','',
            'The same graph seeds and 20 simultaneous starts were used at every width. A synthetic 10,000-vertex timing test on the smallest and largest widths set common iteration counts before scoring. These columns give mean group gaps for the standard reduction. The final column averages completed iterations per graph across eight graphs and both seeds within the 180-second budget.','',
            '| Width | Method | '+' | '.join(f'Gap at {i} (%)' for i in iterations)+' | Gap at 180 s (%) | Mean iterations |',
            '|---:|---|'+'---:|'*(len(iterations)+2)]
    for (w,m),r in summary.items():
        lines.append(f'| {w} | {NAMES[m]} | '+' | '.join(f"{r[f'standard_gap_pct_{k}']:.3f}" for k in iterations)+
                     f" | {r['standard_gap_pct']:.3f} | {r['standard_mean_steps']:,.1f} |")
    lines+=['','## Individual instances','',
            f'On G70 the highest standard mean cut was {g70["standard_cut"]:,.1f} ± {g70["standard_cut_sd"]:.1f} of 9,591 with {NAMES[g70["method"]]} at width {g70["width"]}. The best individual cut was {g70_best[0]:,} with {NAMES[g70_best[2]]} {g70_best[3]} at width {g70_best[1]}, seed {g70_best[4]}. The table shows {NAMES[best["method"]]} at width {best["width"]}, the best standard configuration across the eight graphs.','',
            '| Graph | Vertices | Best known | Standard cut | Standard gap (%) | NLL cut | NLL gap (%) |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for r in graphs:
        if r['width']==best['width'] and r['method']==best['method']:
            lines.append(f"| {r['graph']} | {r['vertices']:,} | {r['best_known']:,} | "+
                ' | '.join(format_stat(r,k) for k in ['standard_cut','standard_gap_pct','nll_cut','nll_gap_pct'])+' |')
    lines+=['','## Protocol and verification','',
            'I used the recommended two-seed pilot for the three CPMpy methods and both reductions at four layers with three heads. The 48 new trainings used AdamW at 0.0001 and batch 512 for 5,000 epochs on 9,000 100-vertex graphs. Checkpoints were selected by the first minimum ten-step validation loss on 1,000 separate graphs every ten epochs. Each graph had 180 seconds on one H100. The 12 width-128 models retain the original timed cuts and step counts. Replays supplied only their fixed-iteration values. The five-seed extension is outside this pilot.','',
            'The first CPU startup stopped before training because the mounted shell file was absent. The second release used the pinned image’s system shell file. Both width extremes fit a batch of 512. The independent CPU audit loaded all checkpoints at their exact sizes, checked hashes and first-minimum selection, and recomputed all reported cuts from assignments and edges.','',
            f'The width-232 Gödel NLL run with seed 1479 had a validation loss of 11,940.7 at epoch 3,260. Its selected checkpoint was from epoch {width232["epoch"]:,} with validation loss {width232["validation_loss"]:,.2f} and achieved a {width232["gap_pct"]:.3f}% gap. The run is included.','',
            '## H100 startup benchmark','',
            'Peak allocated memory and step rates refer to the brief pre-training checks at batch 512. The solver test used a synthetic 10,000-vertex graph.','',
            '| Width | Training peak (GiB) | Updates/s | Solver peak (GiB) | Solver steps/s |',
            '|---:|---:|---:|---:|---:|',
            *[f'| {x["width"]} | {x["train_peak_bytes"]/2**30:.2f} | {x["steps_per_second"]:.2f} | {x["solve_peak_bytes"]/2**30:.2f} | {x["solver_steps_per_second"]:.2f} |' for x in benchmark['checks']],'',
            '[Per-graph means and SDs for all models](per_graph_summary.csv) · [Per-graph cuts and steps by seed](per_graph.csv) · [Per-seed group scores](per_seed.csv) · [All paired comparisons](summary.csv) · [H100 benchmark](benchmark_results.json) · [Audit](audit_verified.json) · [Job IDs](STATUS.md) · [Lights Out and parent results](../scaling_coverage_20261212/REPORT.md)']
    (REC/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(lines[4],lines[lines.index('## Individual instances')+2])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    main()

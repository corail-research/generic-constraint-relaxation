"""Join verified scores to the paper by task, size, method, training loss, and split."""
from collections import defaultdict,Counter
import csv,math,json
from statistics import mean,stdev
from dispatch import TOP,WORK,read,sha,jobs,PAPER_HASH
from targets import targets,key,label,KEY
from protocol import plan,SEEDS,PHASE1,EXTRA

SIZES={'sudoku':9,'color5':5,'color10':10}
STUDIES=['sudoku_satnet_select_5x6','neglog_sudoku_gc_v1']
NAME={'sudoku':'Sudoku','color5':'5-color','color10':'10-color','golfers':'Social golfers',
      'magic':'Magic sequence','interval':'All-interval','nonogram':'Nonogram','minesweeper':'Minesweeper'}
METHOD={'cpsat':'CP-SAT','original':'Original','dedicated':'Dedicated','godel':'Gödel','product':'Product','lukasiewicz':'Łukasiewicz'}


def save(name,rows,fields=None):
    path=TOP/name
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]),extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def denominator(task,split):
    if task=='sudoku':return 1000 if split=='id' else 18000
    return 1200 if task in PHASE1 else 500


def measure(task,n,m,nll,split,score,**kwargs):
    s,t=score['solved'],score['total']
    assert type(s)==int and 0<=s<=t==denominator(task,split)
    return dict(**label(task,n,m,nll,split),solved=s,total=t,pct=100*s/t,**kwargs)


def history():
    out=[]
    for idx,study in enumerate(STUDIES):
        rec=TOP.parent/study
        p=read(rec/'plan.json')
        assert sha(rec/'release.tar.gz')==p['sha256']
        obs=read(rec/'observation.json')
        by={r['arm']:r for r in (obs['workers'] if idx else obs)}
        for i,expected in enumerate(p['lanes'],1):
            name=f'lane{i}'
            get=lambda kind:read(rec/(name+'_'+kind+'.json'))
            status,job,data=get('status'),get('job'),get('results')
            assert by[name]['job_id']==job['id']==status['job_id']
            assert by[name]['state']=='SUCCEEDED' and by[name]['worker']==status['status']=='done'
            assert status['target_metrics']['arms_completed']['met'] and data['completed']==len(expected)
            for r,spec in zip(data['arms'],expected,strict=True):
                assert not r['smoke']
                if idx:
                    task,m,seed=spec
                    assert [r['task'],r['method'],r['seed']]==spec and r['negative_log']
                    nll=True
                    scores=r['scores']
                    checkpoint,digest,epoch=r['checkpoint'],r['sha256'],r['selected_epoch']
                else:
                    assert [r['arm'],r['replicate']]==spec and r['budget']==2000
                    task,m,nll,seed='sudoku',r['arm'].removesuffix('_neglog'),r['arm'].endswith('_neglog'),1478+spec[1]
                    assert seed==r['seed'] and r['selection']['validation_calls']==500
                    scores={'ood':r}
                    checkpoint,digest,epoch=r['best'],r['best_sha256'],r['selection']['best_epoch']
                assert seed in SEEDS and len(digest)==64 and checkpoint.startswith(p['base']+'/')
                assert set(scores)==({'ood'} if task=='sudoku' else {'id','ood'})
                for split,score in scores.items():
                    out.append(measure(task,SIZES[task],m,nll,split,score,study=study,seed=seed,
                        layers=3 if task=='color5' else 7,epochs=3000 if task=='color5' else 5000,
                        selected_epoch=epoch,job_id=job['id'],checkpoint=checkpoint,checkpoint_sha256=digest))
    assert len(out)==155 and len({(r['study'],key(r),r['seed']) for r in out})==155
    assert len({(r['study'],key(r)[:-1],r['seed']) for r in out})==105
    assert len({r['checkpoint_sha256'] for r in out})==90
    return out


def solvers(records):
    solved=[]
    for r in records:
        if r['group']!='cpsat' or r['state']!='SUCCEEDED':continue
        res=read(TOP/'cpsat'/(r['lane']+'_results.json'))
        assert res['job_id']==r['job_id'] and res['verified'] and res['workers']==6 and res['budget_s']==10
        assert res['ortools']=='9.14.6206' and res['total']==sum(res['states'].values())
        assert res['solved']==sum(res['states'].get(k,0) for k in ('FEASIBLE','OPTIMAL'))
        task=res['task']
        solved.append(measure(task,SIZES[task],'cpsat',False,res['split'],res,job_id=r['job_id'],
                       input_sha256=res['input_sha256'],infeasible=res['states'].get('INFEASIBLE',0),unknown=res['states'].get('UNKNOWN',0)))
    ref=read(TOP/'phase2_cpsat.json')
    assert ref['ortools']=='9.14.6206' and ref['workers']==6
    assert [(r['task'],r['n']) for r in ref['rows']]==list(EXTRA)
    for r in ref['rows']:
        assert r['solved']==r['count']==sum(r['status'].values())==500
        solved.append(measure(r['task'],r['n'],'cpsat',False,'test',dict(total=500,solved=r['solved']),
                   job_id='local-mac',input_sha256=r['input_sha256'],infeasible=0,unknown=0))
    return solved


def production(records,cp):
    root=TOP/'neural'
    p=read(root/'plan.json')
    assert p['lanes']==plan() and sha(TOP/'phase2_cpsat.json')==p['phase2_reference']
    reference={(s['task'],s['size'],s['split']):s['input_sha256'] for s in cp}
    runs=[]
    scores=[]
    for r in records:
        if not r['gpu']:continue
        lane=r['lane']
        cases=p['lanes'][int(lane[4:])-1]
        if r['state']=='SUCCEEDED' or r.get('evidence')=='remote_status_and_results':
            result=read(root/(lane+'_results.json'))
            assert result['verified'] and not result['smoke'] and result['completed']==20 and result['job_id']==r['job_id']
            rows=result['runs']
            assert len(rows)==20
        else:
            path=root/(lane+'_summary.json')
            rows=read(path) if path.exists() else []
        assert len(rows)<=20
        for j,c in enumerate(cases):
            tag=c['tag']
            state='scored' if j<len(rows) else ('active' if r.get('stage','').startswith(tag+'_') and r['state']=='RUNNING' else
                'unconfirmed' if r['state'] not in ('QUEUED','RUNNING','QUEUING','STARTING') else 'scheduled')
            runs.append(dict(**c,lane=lane,position=j+1,job_id=r['job_id'],worker=r['state'],case_status=state,
                             result=r['run_root']+'/'+tag+'/result.json'))
            if j>=len(rows):continue
            row=rows[j]
            assert row['tag']==tag and len(row['sha256'])==len(row['result_sha256'])==64
            assert row['steps']==math.ceil(c['train_count']/c['batch'])*c['epochs']
            assert (row['epoch'] in range(10,5001,10) if c['phase']==1 else row['epoch']==c['epochs'])
            assert set(row['scores'])==({'id','ood'} if c['phase']==1 else {'test'})
            for split,s in row['scores'].items():
                refkey=(c['task'],c['size'],split)
                assert reference.setdefault(refkey,s['sha256'])==s['sha256']
                fixed=s.get('fixed_solved',s['solved'])
                if c['phase']==1:
                    assert s['solved']<=fixed==s['by_step'][str(c['iterations'])]<=s['total']
                    assert s['timed']==c['task'].startswith('color')
                scores.append(measure(c['task'],c['size'],c['method'],c['nll'],split,s,
                      seed=c['seed'],fixed_solved=fixed,fixed_pct=100*fixed/s['total'],selected_epoch=row['epoch'],
                      steps=row['steps'],input_sha256=s['sha256'],job_id=r['job_id'],tag=tag,
                      checkpoint_sha256=row['sha256'],result_sha256=row['result_sha256']))
    assert len(runs)==len({r['tag'] for r in runs})==240
    assert len(scores)==len({(s['seed'],key(s)) for s in scores})
    return runs,scores


def aggregate(paper,old,fresh):
    out=[]
    for ref in paper:
        rec=dict(ref)
        for group,data in [('satnet',old),('neglog',old),('new',fresh),('fixed',fresh)]:
            if group=='fixed' and (ref['method']=='cpsat' or not ref['task'].startswith('color')):selected=[]
            else:
                study={'satnet':STUDIES[0],'neglog':STUDIES[1]}.get(group)
                selected=[r for r in data if key(r)==key(ref) and r.get('study')==study]
            values=[r['fixed_pct' if group=='fixed' else 'pct'] for r in selected]
            if values and group in ('satnet','neglog'):assert {r['seed'] for r in selected}==set(SEEDS)
            avg=mean(values) if values else None
            rec[group+'_n']=len(values)
            rec[group+'_pct']=avg
            rec[group+'_sd']=stdev(values) if len(values)>1 else None
            rec[group+'_delta_pp']=avg-ref['paper_pct'] if avg is not None and ref['paper_pct'] is not None else None
        out.append(rec)
    return out


def controls(records):
    data=read(TOP/'globals.json')['rows']
    assert len(data)==20 and all(r['supported'] and not r['problems'] and 0<r['density']<.01 for r in data)
    check=next(r for r in records if r['group']=='validation2')
    full={}
    inputs=[]
    if check['state']=='SUCCEEDED':
        res=read(TOP/'validation2'/'validation_results.json')
        assert res['verified'] and res['completed']==31 and res['job_id']==check['job_id']
        full={r['case']:r for r in res['globals']}
        assert len(full)==20 and sum(x['solutions'] for x in full.values())==48311 and sum(x['negatives'] for x in full.values())==5120
        for r,ref in zip(res['inputs'],read(TOP/'phase2_cpsat.json')['rows'],strict=True):
            task,n=r['task'],r['size']
            assert (ref['task'],ref['n'],ref['input_sha256'],ref['unique'])==(task,n,r['test']['sha256'],r['test']['unique'])
            inputs.append(dict(task=task,size=n,training_draws=r['train']['count'],unique_train=r['train']['unique'],
                    test_draws=r['test']['count'],unique_test=r['test']['unique'],test_draws_seen_in_train=r['test']['seen_in_train'],
                    train_sha256=r['train']['sha256'],test_sha256=r['test']['sha256']))
        save('inputs.csv',inputs)
    rows=[]
    for r in data:
        for ld,method in enumerate(('godel','lukasiewicz','product')):
            x=full.get(r['case'])
            loss=r['loss'][str(ld)]
            assert loss['sol']['max']==0 and loss['non-sol']['min']>0
            if x:assert x['solutions']==r['n_solutions'] and x['min_negative'][str(ld)]>0
            rows.append(dict(constraint=r['case'],method=method,solutions=r['n_solutions'],density=r['density'],
                max_batched_error=r['seq_diff'][str(ld)],sample_max_valid_loss=loss['sol']['max'],
                sample_min_invalid_loss=loss['non-sol']['min'],all_solutions_passed=True if x else None,
                additional_invalid_draws=x['negatives'] if x else None,additional_min_invalid=x['min_negative'][str(ld)] if x else None))
    save('constraints.csv',rows)
    return inputs,check


def stat(row,group):
    avg=row[group+'_pct']
    if avg is None:return '…' if group=='paper' else '—'
    sd=row[group+'_sd']
    value=f'{avg:.2f}'+(f' ± {sd:.2f}' if sd is not None else '')
    if group=='paper' and row['paper_status']=='missing_sd':value+=' ± …'
    if group=='new' and row['method']!='cpsat' and row['new_n']<5:value+=f" ({row['new_n']}/5)"
    return value


def publish(snapshot):
    records=snapshot['records']
    paper_file=TOP/'paper_targets.json'
    if not paper_file.exists():jobs.save_new(paper_file,dict(sha256=PAPER_HASH,rows=targets()))
    data=read(paper_file)
    assert data['sha256']==PAPER_HASH and len(data['rows'])==89
    old=history()
    cp=solvers(records)
    runs,scores=production(records,cp)
    inputs,checker=controls(records)
    joined=aggregate(data['rows'],old,cp+scores)
    save('comparison.csv',joined)
    save('existing_per_seed.csv',old)
    save('runs.csv',runs)
    save('cp_sat.csv',cp)
    save('new_per_seed.csv',scores,KEY+['solved','total','pct','seed','fixed_solved','fixed_pct','selected_epoch','steps',
                                       'input_sha256','job_id','tag','checkpoint_sha256','result_sha256'])
    save('jobs.csv',records,['group','lane','name','job_id','gpu','goal','state','worker','stage','observed_at',
                            'heartbeat_at','metrics_updated_at','run_root','bundle_sha256','evidence','exit_code','ended_at','artifacts_observed_at'])
    workers=[r for r in records if r['gpu']]
    counts=Counter(r['case_status'] for r in runs)
    n_running=sum(r['state']=='RUNNING' for r in workers)
    finished=sum(r.get('worker')=='done' for r in workers)
    text=['# ConsFormer reproduction','',f"Updated {snapshot['observed_at']} on YUL201. {finished}/12 GPU workers finished. "
          f"{counts['scored']}/240 fresh models have complete test scores. {len(cp)}/17 CP-SAT comparisons are final.",
          '', '[Plan](neural/plan.json) · [All runs](runs.csv) · [Job IDs and storage](jobs.csv) · [Full comparison](comparison.csv) · [New scores](new_per_seed.csv) · [Prior scores](existing_per_seed.csv) · [CP-SAT](cp_sat.csv) · [Constraint checks](constraints.csv)','']
    if finished==12 and counts['scored']==240 and len(cp)==17:
        assert len(scores)==360 and all(r['new_n']==(1 if r['method']=='cpsat' else 5) for r in joined)
        assert len({r['result_sha256'] for r in scores})==240
        assert len({r['checkpoint_sha256'] for r in scores})==230
        assert all(r['fixed_solved']==r['solved'] for r in scores)
        text+=['## Main findings','',
               'The two experiments finished with five seeds for each of 48 settings. Several manuscript results differed substantially. Standard Gödel solved 64.05% of hard Sudoku boards against the table’s 0%. Product NLL solved 20.16% of length-seven magic sequences against 100%. The graph NLL means were closer. Product NLL reached 47.20% on five-color OOD and 15.68% on ten-color OOD, compared with 48.22% and 15.97% in the table.',
               '', 'All 240 runs have distinct result digests and 230 distinct selected checkpoint digests. Dedicated and Product use equivalent collision objectives for standard graph coloring. They produced identical checkpoints in each of the ten matched seed and color pairs. Timed and fixed-cap graph scores agreed for every run.',
               '']
    if any(r.get('evidence')=='remote_status_and_results' for r in workers):
        text+=['**Scheduler availability.** The YUL201 job API returned HTTP 500. The scheduler column retains the lookup errors. We verified the final worker markers and the score summaries on persistent storage by job ID, exit code, target and run order. The last worker finished at 12:31 UTC on December 14, 2026.','']
    elif snapshot['alerts']:text.extend(['**Monitor alerts** '+str(snapshot['alerts']),''])
    text+=['## CPU baselines','',
           'Every graph stays in the denominator. The solver has six threads and 10 seconds per instance. Infeasible means CP-SAT proved that no solution exists. Unknown means the solver returned no decision within budget.','',
           '| Benchmark | Paper % | Solved | Fresh % | Infeasible | Unknown |',
           '|---|---:|---:|---:|---:|---:|']
    for ref in joined:
        if ref['method']!='cpsat' or ref['phase']!=1:continue
        d=next((s for s in cp if key(ref)==key(s)),None)
        row=f"| {NAME[ref['task']]} {ref['split'].upper()} | {stat(ref,'paper')} |"
        if d:row+=f" {d['solved']:,}/{d['total']:,} | {stat(ref,'new')} | {d['infeasible']} | {d['unknown']} |"
        else:
            r=next(r for r in records if r['lane']==ref['task']+'_'+ref['split'])
            row+=f" {r.get('metrics',{}).get('processed','?')} processed | {r['state']} | — | — |"
        text.append(row)
    text+=['','## Experiment 1','',
        'Values are percentages solved, with sample standard deviation across seeds where available. An ellipsis preserves a missing manuscript value. A dash means no completed measurement in that column. The paper’s active table takes precedence over its conflicting discussion of 44.79% Gödel and roughly 50% for the other Sudoku methods.',
        '', 'The 105 earlier run records cover 90 distinct checkpoint hashes. The five Product NLL Sudoku checkpoints occur in both studies. Dedicated and Product NLL graph checkpoints coincide at each seed and color count. We keep the earlier columns separate. The old five-color runs used three layers and 3,000 epochs. The new runs use four and 5,000.',
        '', 'The two historical columns correspond to the [30-run Sudoku study](../../FINAL_SUDOKU_RESULTS.md) and [75-run NLL study](../neglog_sudoku_gc_v1/REPORT.md). The prior CSV includes their extra baselines. Historical graph scores use fixed iteration budgets. The new graph score requires a solution within both 10 seconds and the iteration cap. Fixed-cap scores are also in the comparison CSV.','']
    for t in PHASE1:
        text += [f'### {NAME[t]}','','| Method | Split | Paper | Prior Sudoku | Prior NLL | Fresh | Fresh fixed cap |',
                 '|---|---|---:|---:|---:|---:|---:|']
        for r in joined:
            if r['task']!=t or r['method']=='cpsat':continue
            title=METHOD[r['method']]+(' NLL' if r['objective']=='nll' else '')
            cells=[title,r['split'].upper()]+[stat(r,s) for s in ('paper','satnet','neglog','new','fixed')]
            text.append('| '+' | '.join(cells)+' |')
        text.append('')
    text+=['## Experiment 2','',
        'CP-SAT solved all 5,500 trials. For each of the first five problem sizes, all 500 trials use one fixed CSP. Social golfers uses the same CP solution baseline for both training objectives. The neural trials vary their initial assignment and stochastic trajectory. Grid draws may repeat.','',
        '| Task | Size | Loss | Paper Łukasiewicz | Fresh Łukasiewicz | Paper Product | Fresh Product | CP-SAT % |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in joined:
        if r['phase']!=2 or r['method']!='lukasiewicz':continue
        pro=next(x for x in joined if key(x)==key(dict(r,method='product')))
        base=next(x for x in joined if x['method']=='cpsat' and (x['task'],x['size'])==(r['task'],r['size']))
        n=r['size']
        size='3-3-3' if r['task']=='golfers' else f'{n}×{n}' if r['task'] in ('nonogram','minesweeper') else str(n)
        text.append('| '+' | '.join([NAME[r['task']],size,'NLL' if r['objective']=='nll' else 'Standard',
            stat(r,'paper'),stat(r,'new'),stat(pro,'paper'),stat(pro,'new'),stat(base,'new')])+' |')
    if inputs:
        text+=['','**Difficulty caveat.** All 500 small Nonogram test draws already appear in the 3×3 training set, and 42 of 500 recur for 4×4. Only 443 distinct 3×3 clue sets occur in 4,096 training draws. Use 5×5 Nonograms and the three Minesweeper sizes for comparisons on unseen grid inputs. This audit describes the regenerated draws, so the original paper may have different overlap.','','The [input audit](inputs.csv) matched every remote test fingerprint to its CP-SAT reference and checked both losses on every full-size training and test batch.',
              '', '| Grid | Unique training inputs / 4,096 | Unique test inputs / 500 | Test draws already present in training / 500 |',
              '|---|---:|---:|---:|']
        for r in inputs:
            if r['task'] in ('minesweeper','nonogram'):
                text.append(f"| {NAME[r['task']]} {r['size']}×{r['size']} | {r['unique_train']} | {r['unique_test']} | {r['test_draws_seen_in_train']} |")
    text+=['','## Constraint checks','',
        'The fork’s reference test passed all 20 named constraints and functions for Gödel, Łukasiewicz and Product. Solution density was below 1% for every test CSP. These checks measure correctness on hard assignments, independently of training accuracy.',
        '', ('The full audit also found zero loss on every one of 48,311 CP-SAT solution records and strictly positive loss on 5,120 sampled invalid assignments under each of the three relaxations. Negative sampling cannot establish correctness for all invalid assignments.' if inputs else
             f"Full enumeration and input check worker {checker['state']}, {checker.get('metrics',{}).get('arms_completed','?')}/31 checks."),
        '', 'The [initial audit attempt](validation/validation_observation.json) stopped on an assertion because CPMpy returns the count and variable set together. The [corrected release](validation2/plan.json) unpacks both. This was a separate CPU audit. The training release was unchanged.',
        '','## Worker progress','','| Worker | Scheduler | Stage | Epoch | Updates | Scored / 20 |',
        '|---|---|---|---:|---:|---:|']
    for r in workers:
        m=r.get('metrics',{})
        text.append(f"| {r['lane']} | {r['state']} | {r.get('stage','—')} | {m.get('epoch','—')} | {m.get('updates','—')} | {m.get('arms_completed','—')} |")
    text+=['', 'The [snapshot](observation.json) separates the scheduler state, worker markers, heartbeats and target counts. Workers execute their lists sequentially. Partial results reflect the available seeds and are provisional. A failed read leaves the worker state unknown. Already verified scores retain their original job IDs.',
       '', '## Protocol and interpretation','',
       '- The active experiment tables define the scope. The 16×16 Sudoku draft question and material after the end of the TeX document supply no additional active result rows. Earlier [attention](../rpe_matched_v1/REPORT.md), [GNN](../../GNN_CPMPY_COMPARISON.md), [MaxCut](../maxcut_standard_nll_v1/REPORT.md), and [data scaling](../data_scaling_review_20261212/REPORT.md) experiments are separate comparisons.',
       '- Five fresh seeds (1479–1483) per configuration. The paper specifies five for experiment 1. We also use five for experiment 2. No previous weights are loaded. Each job is preemptible with a 48-hour cap. Every run uses one GPU, AdamW at 0.0001, batch size 512, width 128, three heads, and 10% dropout.',
       '- H100 80 GB replaces A100 40 GB. CP-SAT 9.14.6206 runs on six YUL201 CPU cores for experiment 1 and on the Mac with six solver threads for experiment 2. The paper used an i7-10750H. Hardware and batching affect wall-clock comparisons. A graph batch of up to 64 instances shares its 10-second clock. We stop counting timed successes at that point and keep recording fixed-step successes through 2,300 or 1,450 iterations.',
       '- Experiment 1 uses 5,000 epochs. Selection takes the earliest minimum of a ten-step validation loss checked every ten epochs. SATNet uses 9,000 training boards and 1,000 ID boards for selection. ID accuracy is validation performance. The 18,000 RRN puzzles remain held out until the selected weights are locked. Coloring uses a fixed permutation for 8,500 training and 500 selection graphs, then separate ID and OOD tests of 1,200 each.',
       '- Training starts with uniform admissible one-hot assignments. Original Sudoku uses the upstream squared loss. Dedicated uses the manuscript’s absolute count deviation. Generic Sudoku uses the 810 distinct peer inequalities. NLL applies the fork’s clipped negative log to primitive satisfaction and retains the native global terms.',
       '- Experiment 2 uses the epoch caps because the manuscript gives no numerical convergence rule. The six grid settings use 4,096 generated training puzzles for 1,000 epochs. The five fixed settings draw 512 assignments per epoch for 2,000 epochs. The upstream generator requires at least one free variable. We preserve repeat draws, the upstream symmetry breakers and the equivalent one-based all-interval encoding. Scoring checks proposed solutions against the original constraints, up to 2,000 steps.',
       '',f"Source SHA-256 for the attached manuscript is `{PAPER_HASH}`. [Table extraction](paper_targets.json) · [Training source](neural/source/neural.py) · [CPU solver](cpsat/source/baseline.py) · [Full validation](validation2/source/confirm.py).",
       '', 'Checkpoints and raw logs stay on `snow.home.leo_boisvert`. A local scheduled refresh can read the small status and score summaries every five minutes while this Mac is awake, logged in and connected to YUL201. There are no automatic job resubmissions.','']
    temp=TOP/'REPORT.tmp'
    temp.write_text('\n'.join(text))
    temp.replace(TOP/'REPORT.md')
    print(snapshot['observed_at'],n_running,'workers running',len(cp),'CP-SAT cells',counts['scored'],'fresh scores',flush=True)


if __name__=='__main__':publish(read(TOP/'observation.json'))

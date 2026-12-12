"""Reconcile the two sealed campaigns with EAI and rebuild matched size and graph summaries."""
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
from math import isclose
from statistics import mean, stdev
import csv
import json
import os
import subprocess
import tarfile

from audit_sweeps import AUDIT, LIGHTS, MAXCUT, WORK, read, spec

OUT = WORK/'receipts/scaling_coverage_20261212'
SCALE = read(WORK/'maxcut_study/parameter_scaling.json')
METHODS = ['godel', 'lukasiewicz', 'product']
FORMS = ['standard', 'nll']
SEEDS = list(range(1479, 1484))
SHAPES = dict(small=(432,4), medium=(624,6), midpoint=(968,8), large=(1408,12),
              largest=(2040,18), shallow=(1368,4), deep=(684,16), original_data=(968,8))


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def write(name, rows):
    with (OUT/name).open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reconcile():
    mc, lights = spec(MAXCUT,'maxcut'), spec(LIGHTS,'lights')
    assert [mc, lights] == read(AUDIT/'source/parents.json')
    audit = read(AUDIT/'audit_results.json')
    assert audit['verified'] and audit['parents_sha256'] == digest(AUDIT/'source/parents.json')
    assert audit['counts'] == dict(lights=128, maxcut=30, boards=524288, cuts=1050, arms_completed=158)
    expected = {}
    for root, workers in [(MAXCUT,mc['workers']), (LIGHTS,lights['workers']), (AUDIT,[dict(name='audit')])]:
        plan = read(root/'plan.json')
        assert plan['profile']=='yul201' and plan['account']=='snow.research.er'
        assert digest(root/'release.tar.gz')==plan['sha256']
        with tarfile.open(root/'release.tar.gz') as tf:
            for member in tf:
                if member.isfile():
                    assert tf.extractfile(member).read() == (root/'source'/member.name).read_bytes()
        for worker in workers:
            name = worker['name']
            job = read(root/(name+'_job.json'))
            status = read(root/(name+'_status.json'))
            assert status['job_id']==job['id'] and job['id'] not in expected
            assert job['name']==status['experiment_id']==plan['campaign']+'_'+name
            assert status['status']=='done' and status['exit_code']==0
            count = 158 if root==AUDIT else len(worker['cases'])
            assert status['metrics']['arms_completed']==count
            expected[job['id']] = (job['name'], plan['base']+'/'+name, plan['sha256'], int(root!=AUDIT))
    assert len(expected)==41
    raw = subprocess.check_output(['eai','job','get',*expected,'--format','json'],
            env=dict(os.environ,EAI_PROFILE='yul201'), timeout=90)
    records = []
    for line in raw.splitlines():
        job = json.loads(line)
        name, path, sha, gpu = expected.pop(job['id'])
        run = job['runs'][-1]
        assert job['name']==name and job['account']=='snow.research.er' and not job['alive']
        assert sha in ' '.join(job['command']) and 'EXPERIMENT_RUN_ROOT='+path in job['environmentVars']
        assert job['state']==run['state']=='SUCCEEDED' and run['exitCode']==0
        assert job['resources'].get('gpu',0)==gpu
        model = run['info'].get('gpu_model','')
        assert not gpu or 'H100' in model
        records.append(dict(job_id=job['id'],name=name,root=path,release_sha256=sha,state=job['state'],
                            exit_code=run['exitCode'],gpu=gpu,device=model,ended=run['endedOn']))
    assert not expected
    write('jobs.csv',records)
    return mc, lights


def inventory(study):
    """Remote metadata only. Compare persisted artifacts against the earlier CPU audit."""
    raw=subprocess.check_output(['eai','data','content','ls','snow.home.leo_boisvert','--path',
        study['base'].removeprefix('/mnt/home'),'--max-depth','3','--format','json',
        '--fields','name,size,kind,modified'],env=dict(os.environ,EAI_PROFILE='yul201'),timeout=90)
    files={x['name']:x for x in map(json.loads,raw.splitlines()) if x['kind']=='file'}
    before=datetime.fromisoformat(read(AUDIT/'audit_status.json')['started_at'])
    def check(name):
        meta=files[name]
        assert meta['size']>0 and datetime.fromisoformat(meta['modified'])<before, name
        return meta['size']
    check('release.tar.gz')
    for worker in study['workers']:
        for filename in ['status.json','results.json']:
            check(worker['name']+'/'+filename)
    details=[]
    with (AUDIT/'checkpoints.csv').open() as f:
        for row in csv.DictReader(f):
            if row['study']!=study['kind']: continue
            path=row['checkpoint'].removeprefix(study['base']+'/')
            folder=path.rsplit('/',1)[0]
            if study['kind']=='maxcut':
                scores=['locked_checkpoint.json','gset.json']+[g+'_assignment.pt' for g in study['graphs']]
            else:
                scores=['selection_lock.json','boards_5.json','boards_7.json']
            for name in ['progress.json','validation.json',*scores]:
                check(folder+'/'+name)
            details.append(dict(study=study['kind'],checkpoint=row['checkpoint'],sha256_at_audit=row['sha256'],
                                bytes=check(path),modified=files[path]['modified'],related_files=len(scores)+2))
    assert {x for x in files if x.startswith('lane') and x.endswith('/best.pt')}=={
        row['checkpoint'].removeprefix(study['base']+'/') for row in details}
    return details


def indexed(root, study, keys):
    results = {}
    with (AUDIT/'checkpoints.csv').open() as f:
        checkpoints = {r['checkpoint']:r for r in csv.DictReader(f) if r['study']==study['kind']}
    for worker in study['workers']:
        data = read(root/(worker['name']+'_results.json'))
        for row, case in zip(data['runs'],worker['cases'],strict=True):
            key = tuple(row[k] for k in keys)
            if root==LIGHTS:
                assert all(row[k]==v for k,v in case.items())
                path, sha = row['checkpoint'], row['checkpoint_sha256']
                steps, selected = row['updates'], row['selected_update']
            else:
                assert list(key)==case
                path = study['base']+'/'+worker['name']+'/'+'_'.join(map(str,key))+'/best.pt'
                sha, steps, selected = row['sha256'], row['epochs'], row['epoch']
            ckpt = checkpoints.pop(path)
            assert key not in results and ckpt['job_id']==worker['id'] and ckpt['sha256']==sha
            assert (steps, selected)==(int(ckpt['total_steps']),int(ckpt['selected_step']))
            results[key] = row
    assert not checkpoints
    return results


def verify_lights(study):
    data = indexed(LIGHTS,study,('label','method','form','seed'))
    methods = ['dedicated',*METHODS]
    assert set(data)==set(product(SHAPES,methods,FORMS,SEEDS[:2]))
    cfg = study['config']
    assert cfg['eval_steps']==2048 and cfg['updates']==4096
    assert digest(LIGHTS/'source/config.json')==read(LIGHTS/'plan.json')['config_sha256']
    output=[]
    for label, method, form in product(SHAPES,methods,FORMS):
        w,d = SHAPES[label]
        models = [data[label,method,form,s] for s in SEEDS[:2]]
        params = d*(12*w*w+14*w)+6*w+7
        for r in models:
            assert r['updates']==4096 and r['validation_checks']==17 and not r['smoke']
            assert (r['width'],r['layers'])==(w,d)
            assert r['parameters']==r['actual_parameters']==params, (label,params,r['actual_parameters'])
            assert r['train_count']==(32768 if label=='original_data' else 131072)
            assert r['train_order_sha256']==cfg['inputs']['schedules'][str(r['seed'])][str(r['train_count'])]
            assert r['initial_weights_sha256']==data[label,method,'standard',r['seed']]['initial_weights_sha256']
        row = dict(label=label,width=w,layers=d,trainable=params,method=method,loss=form,seeds=2)
        for panel,sha_key in [('5','test_sha256'),('7','transfer_sha256')]:
            scores = [r['scores'][panel] for r in models]
            assert all(s['sha256']==cfg['inputs'][sha_key] and s['total']==2048 and
                       s['solved']==s['by_step']['2048'] for s in scores)
            rates = [100*s['solved']/s['total'] for s in scores]
            for metric,vals in [('solved_pct',rates),('wrong_lamps',[s['mean_best_errors'] for s in scores])]:
                row[f'{panel}x{panel}_{metric}']=mean(vals)
                row[f'{panel}x{panel}_{metric}_sd']=stdev(vals)
        output.append(row)
    write('lights_by_size.csv',output)
    for label in SHAPES:
        sub = [r for r in output if r['label']==label]
        print(label, sub[0]['trainable'],[(best['method'],best['loss'],round(best[k],4),round(best[k+'_sd'],4))
             for k in ['5x5_solved_pct','7x7_solved_pct'] for best in [max(sub,key=lambda r:r[k])]])
    large=[r for r in data.values() if r['label']=='largest']
    print('largest, update 64, improved, min/max zero gradients',sum(r['selected_update']==64 for r in large),
          sum(r['validation_loss']<r['initial_validation_loss'] for r in large),
          [fn(100*r['zero_grad_steps']/4096 for r in large) for fn in [min,max]])


def verify_maxcut(study):
    data=indexed(MAXCUT,study,('method','form','seed'))
    assert set(data)==set(product(METHODS,FORMS,SEEDS))
    assert SCALE['parent_campaign']==study['campaign'] and SCALE['paper_seeds']==SEEDS
    assert [(v['width'], v['fork_trainable']) for v in SCALE['widths']]==[
        (w,4*(14*w*w+16*w)+6*w+7) for w in [40,72,128,232,408]]
    plan=read(MAXCUT/'source/plan.json')
    assert (plan['epochs'],plan['starts'],plan['seconds'])==(5000,20,180)
    assert 'hidden_size=24 if small else 128, layer_count=1 if small else 4, head_count=3' in (MAXCUT/'source/model.py').read_text()
    graphs={v['graph']:v for v in SCALE['graphs']}
    refs=study['graphs']
    assert len(refs)==35 and list(graphs)==[g for g in refs if refs[g]['group']=='GSETS_3k']
    assert list(graphs)==['G48','G49','G50','G55','G58','G60','G63','G70']
    for g, v in graphs.items():
        meta=study['inputs']['files'][g]
        assert v['parent_graph_index']==list(refs).index(g) and v['vertices']==meta['shape'][1]
        assert v['edge_sha256']==meta['edge_sha256'] and v['best_known']==refs[g]['bks']==meta['bks']
    for (m,f,s),r in data.items():
        assert r['epochs']==5000 and set(r['gset'])==set(refs)
        assert r['initial_head_sha256']==data[m,'standard',s]['initial_head_sha256']
    with (MAXCUT/'gset_per_graph.csv').open() as stream:
        remaining=set(product(METHODS,FORMS,SEEDS,refs))
        for row in csv.DictReader(stream):
            m,f,s,g=row['method'],row['loss'],int(row['seed']),row['graph']
            remaining.remove((m,f,s,g))
            assert data[m,f,s]['gset'][g]==int(row['cut']) and refs[g]['bks']==int(row['best_known'])
        assert not remaining
    with (AUDIT/'checkpoints.csv').open() as f:
        parents={(x['method'],x['loss'],int(x['seed'])):x for x in csv.DictReader(f) if x['study']=='maxcut'}
    assert set(parents)==set(data)
    coverage=[]
    for width, (m,f,s) in product(SCALE['widths'],sorted(data)):
        existing=width['width']==128
        record=parents[m,f,s] if existing else {}
        r=data[m,f,s] if existing else {}
        coverage.append(dict(width=width['width'],trainable=width['fork_trainable'],method=m,loss=f,seed=s,
            pilot=s in SCALE['pilot_seeds'],primary_scores=len(graphs) if existing else 0,
            selected_epoch=r.get('epoch',''),checkpoint=record.get('checkpoint',''),
            checkpoint_sha256=r.get('sha256',''),**{g:r.get('gset',{}).get(g,'') for g in graphs}))
    assert len(coverage)==150 and sum(not r['primary_scores'] for r in coverage)==120
    assert sum(r['pilot'] and not r['primary_scores'] for r in coverage)==48
    write('maxcut_width_coverage.csv',coverage)
    for a in SCALE['width_128_pilot_anchors']:
        r=data[a['method'],a['loss'],a['seed']]
        assert r['sha256']==a['checkpoint_sha256'] and {g:r['gset'][g] for g in graphs}==a['cuts']
    output=[]
    for graph in [*graphs,'all_eight']:
        subset=list(graphs) if graph=='all_eight' else [graph]
        bks=sum(refs[g]['bks'] for g in subset)
        for m in METHODS:
            row=dict(width=128,trainable=926471,graph=graph,vertices=graphs.get(graph,{}).get('vertices',''),
                     best_known=bks,method=m,seeds=len(SEEDS))
            gaps={}
            for f in FORMS:
                cuts=[sum(data[m,f,s]['gset'][g] for g in subset) for s in SEEDS]
                gaps[f]=[100*(bks-c)/bks for c in cuts]
                row[f+'_cut']=mean(cuts)
                row[f+'_cut_sd']=stdev(cuts)
                row[f+'_gap_pct']=mean(gaps[f])
                row[f+'_gap_pct_sd']=stdev(gaps[f])
            delta=[a-b for a,b in zip(gaps['nll'],gaps['standard'])]
            row.update(nll_minus_standard_pp=mean(delta),nll_minus_standard_pp_sd=stdev(delta))
            output.append(row)
    with (MAXCUT/'summary.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['size_group']!='≥3,000':continue
            new=next(x for x in output if x['graph']=='all_eight' and x['method']==r['method'])
            col=r['loss']+('_pp' if r['loss']=='nll_minus_standard' else '_gap_pct')
            assert isclose(new[col],float(r['mean'])) and isclose(new[col+'_sd'],float(r['sample_sd']))
    write('maxcut_by_graph.csv',output)
    for r in output:
        print(r['graph'],r['method'],*(round(r[k],3) for k in ['standard_cut','standard_gap_pct','nll_gap_pct']))


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Checks require assertions')
    OUT.mkdir(exist_ok=True)
    mc,lights=reconcile()
    remote=inventory(mc)+inventory(lights)
    assert len(remote)==158
    print('Remote checkpoints and total bytes',len(remote),sum(r['bytes'] for r in remote))
    write('remote_inventory.csv',remote)
    verify_lights(lights)
    verify_maxcut(mc)
    checked=datetime.now(timezone.utc).isoformat()
    (OUT/'verified.json').write_text(json.dumps(dict(checked_at=checked,
         audit_job=read(AUDIT/'audit_status.json')['job_id'],audit=read(AUDIT/'audit_results.json'),
         files={p.name:digest(p) for p in OUT.glob('*.csv')}),indent=2)+'\n')
    print(checked)

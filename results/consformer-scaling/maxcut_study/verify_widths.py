"""CPU-only audit of locked pilot checkpoints and every reported cut on the persistent mount."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import torch
from expmon.reporter import atomic_json, report_metrics

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'fork'))
from width_plan import read, model_for_width, GRAPHS, WIDTHS


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def load(path):
    return torch.load(path,weights_only=True,map_location='cpu')


def assert_cut(parts, edges, size, expected):
    assert parts.shape==(size,) and torch.all((parts==0)|(parts==1))
    u,v,w=edges
    assert int(torch.dot(w.long(),(parts[u].long()-parts[v].long()).abs()))==expected


def verify():
    torch.set_num_threads(1)
    spec=read(HERE/'audit_input.json')
    plan=spec['plan']
    base=Path(plan['base'])
    assert sha(base/'release.tar.gz')==plan['sha256']
    assert sha(HERE/'sweep.json')==plan['sweep_sha256']
    sweep=read(HERE/'sweep.json')
    data=read(HERE/'inputs.json')
    assert read(base/'benchmark/status.json')['status']=='done'
    iterations=read(base/'benchmark/results.json')['iterations']
    assert iterations==spec['iterations']
    edges={}
    for g in sweep['graphs']:
        path=Path(data['folder'])/(g['graph']+'_edges.pt')
        assert sha(path)==g['edge_sha256']
        edges[g['graph']]=load(path)
    assert list(edges)==list(GRAPHS)
    for split,key in [('train','train'),('test','validation')]:
        assert sha(Path(data['folder'])/('maxcut_100_'+split+'.pt'))==sweep['train'][key+'_sha256']
    counts=dict(arms_completed=0,new_models=0,replayed=0,primary_cuts=0,fixed_cuts=0)
    seen=set()
    heads={}
    for i,(record,cases) in enumerate(zip(spec['jobs'],plan['lanes'],strict=True),1):
        lane=base/f'lane{i}'
        status=read(lane/'status.json')
        assert (status['job_id'],status['experiment_id'])==(record['id'],plan['campaign']+'_'+lane.name)
        assert status['status']=='done' and status['exit_code']==0 and status['metrics']['arms_completed']==len(cases)
        assert read(lane/'storage_preflight.json')['status']=='passed'
        runtime=read(lane/'runtime.json')
        assert 'H100' in runtime['device'] and runtime['compiled_pairs']==4950
        results=read(lane/'results.json')
        assert canonical(results)==record['digest'] and results['verified']
        assert results['iterations']==iterations and results['benchmark_sha256']==sha(base/'benchmark/results.json')
        for c,row in zip(cases,results['runs'],strict=True):
            assert all(row[k]==c[k] for k in ('method','form','seed','width','parameters','task_id','action'))
            assert row['task_id'] not in seen
            seen.add(row['task_id'])
            folder=lane/c['task_id']
            replay=c['width']==128
            src=Path(c['checkpoint']).parent if replay else folder
            lock=read(src/'locked_checkpoint.json')
            assert lock['sha256']==row['checkpoint_sha256']==sha(src/'best.pt')
            assert all(lock[k]==row[k] for k in ['method','form','seed','epoch','epochs','validation_loss','initial_head_sha256'])
            assert lock['epochs']==5000 and lock['validation_sha256']==sweep['train']['validation_sha256']
            if replay:
                assert lock==read(folder/'parent_lock.json') and lock['sha256']==c['checkpoint_sha256']
                assert not (folder/'best.pt').exists()
                prior=read(src/'gset.json')
            else:
                assert lock['width']==c['width'] and lock['parameters']==c['parameters']
            trace=read(src/'validation.json')
            assert [k for k,v in trace]==list(range(10,5001,10)) and all(math.isfinite(v) for k,v in trace)
            assert min(trace,key=lambda x:x[1])==[lock['epoch'],lock['validation_loss']]
            assert read(src/'progress.json')['epoch']==5000
            key=(c['width'],c['seed'])
            assert heads.setdefault(key,lock['initial_head_sha256'])==lock['initial_head_sha256']
            net=model_for_width(c['width'],'cpu')
            net.load_state_dict(load(src/'best.pt'),strict=True)
            assert sum(p.numel() for p in net.parameters() if p.requires_grad)==c['parameters']==WIDTHS[c['width']]
            del net
            graph_scores=read(folder/'gset.json')
            assert graph_scores==row['graphs'] and set(graph_scores)==set(edges)
            for g in sweep['graphs']:
                name,n=g['graph'],g['vertices']
                graph=graph_scores[name]
                assert (graph['graph_seed'],graph['bks'])==(c['seed']+200000+g['parent_graph_index'],g['best_known'])
                detail=read(folder/(name+'_detail.json'))
                primary=prior[name] if replay else detail
                assert graph['cut']==primary['cut']==max(primary['per_start_best'])
                assert graph['steps']==primary['steps']>=iterations[-1]
                assert (primary['starts'],len(primary['per_start_best']),primary['seconds'])==(20,20,180)
                assert primary['elapsed']>=180
                if replay:assert graph['cut']==c['primary_cuts'][name] and detail['steps']==iterations[-1]
                assert_cut(load(src/(name+'_assignment.pt')),edges[name],n,graph['cut'])
                counts['primary_cuts']+=1
                fixed=load(folder/(name+'_fixed.pt'))
                assert set(fixed)==set(graph['at_step'])==set(map(str,iterations))
                assert graph['at_step']==detail['at_step']
                prev=0
                for k in iterations:
                    cut=graph['at_step'][str(k)]
                    assert prev<=cut<=graph['cut']
                    assert_cut(fixed[str(k)],edges[name],n,cut)
                    counts['fixed_cuts']+=1
                    prev=cut
            bks=sum(g['best_known'] for g in sweep['graphs'])
            assert math.isclose(row['gap_pct'],100*(bks-sum(r['cut'] for r in graph_scores.values()))/bks,abs_tol=1e-12)
            counts['replayed' if replay else 'new_models']+=1
            counts['arms_completed']+=1
            report_metrics(counts.copy(),stage='verified_'+c['task_id'])
    assert seen=={t['task_id'] for t in sweep['tasks']}
    assert counts==dict(arms_completed=60,new_models=48,replayed=12,primary_cuts=480,fixed_cuts=480*len(iterations))
    atomic_json(Path(os.environ['EXPERIMENT_RUN_ROOT'])/'results.json',
                dict(verified=True,counts=counts,iterations=iterations,audit_input_sha256=sha(HERE/'audit_input.json')))
    report_metrics(counts,stage='verified_all_widths')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    verify()

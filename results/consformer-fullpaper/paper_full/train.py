"""One immutable campaign, 12 independent workers, 20 runs each."""
from dispatch import *
from protocol import config,settings,plan


def preflight(rec):
    row=observe(rec,'preflight')
    assert row['state']=='SUCCEEDED' and row['worker']=='done'
    assert read(rec/'preflight_status.json')['target_metrics']['arms_completed']['met']
    result=read(rec/'preflight_results.json')
    assert result['job_id']==row['job_id'] and result['verified'] and result['smoke'] and result['completed']==48
    assert [x['tag'] for x in result['runs']]==[config(*x,1479)['tag'] for x in sum(settings(),[])]
    assert all(x['steps']>0 and len(x['sha256'])==64 and x['params']>0 for x in result['runs'])
    assert read(rec/'plan.json')['lanes']==plan()


def first_step(rec):
    row=observe(rec,'lane1')
    assert row['state'] in ('RUNNING','SUCCEEDED') and row.get('worker') in ('running','done')
    assert row['metrics'].get('updates',0)>=1 or row['metrics'].get('arms_completed',0)>0
    from review import eai
    import tempfile
    pre=read(rec/'plan.json')['base'].removeprefix('/mnt/home')+'/lane1'
    entries=eai('data','content','ls',jobs.MOUNT,'--path',pre,'--max-depth','1','--fields','name,size','--format','json')
    sizes={r['name']:r['size'] for r in map(json.loads,entries.splitlines()) if r}
    assert 0<sizes['runtime.json']<=12000
    with tempfile.TemporaryDirectory(prefix='repro-health-') as tmp:
        eai('data','pull',jobs.MOUNT,pre+'/runtime.json:info.json',tmp)
        runtime=read(Path(tmp)/'info.json')
    assert not Path(tmp).exists() and 'H100' in runtime['device']
    assert runtime['job_id']==row['job_id'] and runtime['case'] in plan()[0] and runtime['steps']==1
    assert runtime['first_head_gradient']>0
    jobs.atomic_json(rec/'startup.json',runtime)


def launch(stage,action):
    rec=TOP/stage
    with lock(rec):
        if action=='preflight':
            assert len(read(TOP/'phase2_cpsat.json')['rows'])==11
            files=['neural.py','phase1.py','phase2.py','problems.py','protocol.py','test_objectives.py']
            files.append(Path('../receipts/paper_full_v1/phase2_cpsat.json'))
            prepare(stage,files,'neural.py',dict(lanes=plan(),peak_gpus=12,hardware='H100',epochs=5000,
                    graph_time_cap_s=10,phase2_reference=sha(TOP/'phase2_cpsat.json')))
            upload(rec)
            submit(rec,'preflight',48,3600,True)
        elif action=='first':
            preflight(rec)
            submit(rec,'lane1',20,172800)
        elif action=='rest':
            preflight(rec)
            first_step(rec)
            lanes=[]
            for j in range(2,13):
                lane=f'lane{j}'
                if (rec/(lane+'_request.json')).exists():
                    assert (rec/(lane+'_job.json')).exists(),'unresolved submission'
                else:lanes.append(lane)
            with ThreadPoolExecutor(3) as p:list(p.map(lambda lane:submit(rec,lane,20,172800),lanes))
        else:raise ValueError(action)


if __name__=='__main__':launch(*sys.argv[1:])

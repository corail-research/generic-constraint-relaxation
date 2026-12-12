"""Freeze the input builder and the compute-matched Lights Out study as separate EAI releases."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path[:0] = [str(WORK), str(WORK / 'final_sudoku')]
import launch_final as jobs

HISTORY = WORK / 'receipts/csp_scale_train_v1'
SOURCE = HISTORY / 'recovery/source'
DATA = WORK / 'receipts/lights_scale_inputs_v1'
PREVIOUS = WORK / 'receipts/lights_scaling_900m_v2'
REC = WORK / 'receipts/lights_scaling_900m_v3'
SEEDS = [1479, 1480]
METHODS = ['dedicated', 'godel', 'lukasiewicz', 'product']
SHAPES = [('small', 432, 4), ('medium', 624, 6), ('midpoint', 968, 8),
          ('large', 1408, 12), ('largest', 2040, 18),
          ('shallow', 1368, 4), ('deep', 684, 16)]


def schedule():
    shapes = {name: dict(width=w, layers=d, parameters=d * (12*w*w + 14*w) + 6*w + 7)
              for name, w, d in SHAPES}
    # One loss and seed per worker. Spread the 16 largest runs across 16 GPUs.
    groups = [(SEEDS[0], ['small', 'largest', 'medium', 'shallow']),
              (SEEDS[1], ['largest', 'small', 'medium', 'shallow']),
              (SEEDS[0], ['midpoint', 'large', 'deep', 'original_data']),
              (SEEDS[1], ['large', 'midpoint', 'deep', 'original_data'])]
    tasks = []
    for seed, order in groups:
        for method in METHODS:
            for form in ['standard', 'nll']:
                lane = []
                for label in order:
                    architecture = 'midpoint' if label == 'original_data' else label
                    lane.append(dict(method=method, form=form, seed=seed, label=label,
                                     train_count=32768 if label == 'original_data' else 131072,
                                     **shapes[architecture]))
                tasks.append(lane)
    assert len(tasks) == 32 and all(len(lane) == 4 for lane in tasks)
    assert len({(row['method'], row['form'], row['label'], row['seed'])
                for lane in tasks for row in lane}) == 128
    return shapes, tasks


def freeze(rec, data_only):
    rec.mkdir(exist_ok=False)
    src = rec / 'source'
    src.mkdir()
    for directory in ['fork', 'expmon']:
        shutil.copytree(SOURCE / directory, src / directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for file in ['data.py', 'problems.py', 'exact_reference.py', 'job_environment.sh',
                 'storage_preflight.py', 'pilot.py', 'cohorts.py', 'evaluator.py']:
        shutil.copyfile(SOURCE / file, src / file)
    shutil.copyfile(WORK / 'new_classes/scale_train/verify_inputs.py', src / 'verify_inputs.py')
    shutil.copyfile(HERE / 'boards.py', src / 'boards.py')
    prior = json.loads((HISTORY / 'results.json').read_text())
    assert prior['complete']
    config = json.loads((SOURCE / 'config.json').read_text())
    config.update(batch=64, seeds=SEEDS, splits=prior['cohorts']['lights5']['splits'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    campaign = ('lights_inputs_' if data_only else 'lights_900m_') + stamp
    plan = dict(campaign=campaign, base='/mnt/home/generic_consformer/' + campaign,
                profile=jobs.PROFILE, account=jobs.ACCOUNT, fork=jobs.FORK, seeds=SEEDS)
    if data_only:
        shutil.copyfile(HERE / 'prepare_data.py', src / 'lane.py')
    else:
        data_plan = json.loads((DATA / 'plan.json').read_text())
        inputs = json.loads((DATA / 'preflight_results.json').read_text())
        assert inputs['verified'] and inputs['inputs']['train_count'] == 131072
        shapes, lanes = schedule()
        config.update(architectures=shapes, lanes=lanes, data_root=data_plan['base'] + '/preflight',
                      inputs=inputs['inputs'], learning_rate=0.0001, warmup=128,
                      methods=METHODS, forms=['standard','nll'], microbatch=16,
                      eval_steps=2048, eval_batch=128)
        original = json.loads((PREVIOUS / 'source/config.json').read_text())
        def normalized(cfg):
            return dict(cfg, lanes=sorted(json.dumps(r, sort_keys=True) for lane in cfg['lanes'] for r in lane))
        assert normalized(config) == normalized(original)
        assert not list(PREVIOUS.glob('lane*_request.json'))
        previous_plan = json.loads((PREVIOUS / 'plan.json').read_text())
        failed = json.loads((PREVIOUS / 'benchmark_status.json').read_text())
        assert failed['status'] == 'crashed' and failed['stage'] == 'checked_small'
        assert failed['job_id'] == 'cd3adc04-23ba-40a5-aacc-a9592875d730'
        plan.update(repair_of=failed['job_id'], repair='Benchmark the scheduled batches and learning rate. Compare the old constant LR and warmup on identical raw boards.', repair_attempt=1)
        plan.update(architectures=shapes, lanes=lanes, supersedes=previous_plan['campaign'],
                    previous_sha256=previous_plan['sha256'], training_inputs=data_plan['campaign'],
                    peak_h100=len(lanes), total_runs=sum(map(len, lanes)))
        shutil.copyfile(HERE / 'worker.py', src / 'lane.py')
    jobs.atomic_json(src / 'config.json', config)
    setup = (SOURCE / 'setup.sh').read_text().replace('--required-free-gib 5',
                    '--required-free-gib ' + ('2' if data_only else '192'))
    (src / 'setup.sh').write_text(setup)
    subprocess.run(['bash','-n','setup.sh'], cwd=src, check=True)
    for path in src.rglob('*.py'):
        compile(path.read_bytes(), str(path), 'exec')
    bundle = rec / 'release.tar.gz'
    with tarfile.open(bundle, 'w:gz') as tar:
        for path in sorted(src.rglob('*')):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(src))
    plan['sha256'] = hashlib.sha256(bundle.read_bytes()).hexdigest()
    plan['config_sha256'] = hashlib.sha256((src / 'config.json').read_bytes()).hexdigest()
    jobs.save_new(rec / 'plan.json', plan)
    args = ['data','push', jobs.MOUNT, str(bundle) + ':' + plan['base'].removeprefix('/mnt/home') + '/release.tar.gz']
    jobs.save_new(rec / 'upload_request.json', dict(profile=jobs.PROFILE, args=args))
    res = jobs.run(args)
    jobs.save_new(rec / 'upload.json', dict(code=res.returncode, out=res.stdout, err=res.stderr))
    res.check_returncode()


def submit(rec, name, cpu, count, limit):
    jobs.REC, jobs.PLAN = rec, rec / 'plan.json'
    jobs.submit(name, cpu_only=cpu, target_count=count, project='consformer-lights-scaling',
                max_run_seconds=limit)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'data':
        freeze(DATA, True)
        submit(DATA, 'preflight', True, 1, 3600)
    elif mode == 'prepare':
        freeze(REC, False)
        submit(REC, 'preflight', True, 8, 3600)
    else:
        raise ValueError(mode)

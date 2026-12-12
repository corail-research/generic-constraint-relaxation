"""Dispatch the independent Lights Out sweep. The existing LaunchAgent uses this filename."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import hashlib
import json
import sys

from launch_scaling import REC, DATA, PREVIOUS, WORK, jobs, submit
from review import observe_job
sys.path.insert(0, str(WORK / 'new_classes'))
from observe_study import compact
from scaling_report import render

PLAN = json.loads((REC / 'plan.json').read_text())
JOBS = [f'lane{i}' for i in range(1, len(PLAN["lanes"]) + 1)]


def read(root, suffix):
    return json.loads((root / (suffix + '.json')).read_text())


def success(root, name, expected):
    job = read(root, name + '_job')
    status = read(root, name + '_status')
    assert status['job_id'] == job['id'] and status['experiment_id'] == job['name']
    assert status['status'] == 'done' and status['exit_code'] == 0
    assert status['metrics']['arms_completed'] == expected
    assert status['target_metrics']['arms_completed']['met'] is True
    results = read(root, name + '_results')
    assert results['verified']
    return results


def cpu_checks():
    assert len(JOBS) == PLAN['peak_h100'] == 32 and PLAN['total_runs'] == 128
    assert all(len(items) == 4 for items in PLAN['lanes'])
    assert not list(PREVIOUS.glob('lane*_request.json'))
    assert PLAN['config_sha256'] == hashlib.sha256((REC / 'source/config.json').read_bytes()).hexdigest()
    assert PLAN['lanes'] == read(REC / 'source', 'config')['lanes']
    inputs = success(DATA, 'preflight', 1)['inputs']
    assert inputs == read(REC / 'source', 'config')['inputs']
    results = success(REC, 'preflight', 8)
    assert len(results['runs']) == results['completed'] == 8
    assert len({r['initial_weights_sha256'] for r in results['runs']}) == 1
    for lane, row in zip(PLAN['lanes'][:8], results['runs'], strict=True):
        assert all(row[k] == v for k, v in lane[0].items())
        assert row['smoke'] and row['updates'] == 2
        assert all(row['scores'][n]['total'] == 8 for n in ('5', '7'))


def inspect(name):
    job = read(REC, name + '_job')
    assert job['name'] == PLAN['campaign'] + '_' + name
    try:
        # Collect compact status and results. Weights and board outputs stay remote.
        state = observe_job(REC / (name + '_job.json'), REC, name, is_cpu=True)
        if state['state'] in {'SUCCEEDED', 'RUNNING', 'FAILED', 'PREEMPTED'}:
            prefix = PLAN['base'].removeprefix('/mnt/home') + '/' + name
            for artifact in ['runtime', 'results']:
                dest = REC / f'{name}_{artifact}.json'
                if dest.exists() and (artifact == 'runtime' or read(REC, name + '_results').get('verified')):
                    continue
                current = compact(prefix, artifact + '.json')
                if current:
                    jobs.atomic_json(dest, current)
        return state
    except Exception as exc:
        return dict(arm=name, job_id=job['id'], state='observation unavailable', error=str(exc)[:280])


def request_once(name):
    if (REC / (name + '_job.json')).exists():
        return
    if (REC / (name + '_request.json')).exists():
        raise RuntimeError(f'{name} has a submission receipt without a recorded job. Check scheduler before retrying.')
    if name == 'benchmark':
        submit(REC, name, False, 2, 3600)
    else:
        lane = PLAN['lanes'][int(name[4:])-1]
        submit(REC, name, False, len(lane), 86400)


def check_benchmark():
    result = success(REC, 'benchmark', 2)
    runtime = read(REC, 'benchmark_runtime')
    assert 'H100' in runtime['device'] and runtime['kernel']['norm'] > 0
    assert set(result['probes']) == {'small', 'largest'}
    for label, probe in result['probes'].items():
        assert probe['parameters'] == PLAN['architectures'][label]['parameters']
        assert len(probe['train_step_seconds']) == 3 and min(probe['train_step_seconds']) > 0
        assert len(probe['grad_norms']) == 3 and min(probe['grad_norms']) > 0
        assert probe['peak_bytes'] > 0 and probe['grad_norm'] > 0
        assert all(probe['solve_iteration_seconds'][n] > 0 for n in ('5','7'))


def tick(dispatch):
    if not (REC / 'preflight_verified.json').exists():
        state = inspect('preflight')
        if state['state'] != 'SUCCEEDED':
            return 'CPU checks for the 32-worker release', [state]
        cpu_checks()
        jobs.save_new(REC / 'preflight_verified.json', dict(job_id=state['job_id'], verified_at=now()))
    assert read(REC, 'preflight_verified')['job_id'] == read(REC, 'preflight_job')['id']
    cpu_checks()
    if dispatch:
        request_once('benchmark')
    if not (REC / 'benchmark_job.json').exists():
        return 'Ready for the single-H100 benchmark', []
    if not (REC / 'benchmark_verified.json').exists():
        state = inspect('benchmark')
        if state['state'] != 'SUCCEEDED':
            return 'H100 memory and throughput check', [state]
        check_benchmark()
        jobs.save_new(REC / 'benchmark_verified.json', dict(job_id=state['job_id'], verified_at=now()))
    assert read(REC, 'benchmark_verified')['job_id'] == read(REC, 'benchmark_job')['id']
    if dispatch:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(request_once, JOBS))
    with ThreadPoolExecutor(4) as pool:
        states = list(pool.map(inspect, [n for n in JOBS if (REC / (n+'_job.json')).exists()]))
    if len(states) == len(JOBS) and all(r['state'] == 'SUCCEEDED' for r in states):
        for name, lane in zip(JOBS, PLAN['lanes']):
            assert read(REC, name + '_runtime')['kernel']['norm'] > 0
            result = success(REC, name, len(lane))
            assert len(result['runs']) == len(lane)
        return 'Complete', states
    return 'Scaling study', states


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


if __name__ == '__main__':
    with (REC / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (REC / 'complete.json').exists():
            sys.exit(0)
        try:
            stage, states = tick(sys.argv[1:] == ['--dispatch'])
            report = dict(stage=stage, updated_at=now(), jobs=states)
            jobs.atomic_json(REC / 'observation.json', report)
            count = render(PLAN, report)
            print(now(), stage, count, flush=True)
            if stage == 'Complete':
                assert count == PLAN['total_runs']
                jobs.save_new(REC / 'complete.json', dict(completed=count, verified_at=now()))
        except Exception as err:
            jobs.atomic_json(REC / 'last_error.json', dict(time=now(), error=repr(err)[:500]))
            raise

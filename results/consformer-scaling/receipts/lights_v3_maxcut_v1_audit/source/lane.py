"""Read the sealed outputs on EAI. No model, data or solution files leave the mount."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from expmon.reporter import atomic_json, report_metrics

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canonical(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def selection(trace, expected, selected, loss):
    assert [u for u, v in trace] == list(expected)
    assert all(math.isfinite(v) for _, v in trace)
    assert tuple(min(trace, key=lambda pair: pair[1])) == (selected, loss)


def replay(boards, witness, n, score, bands=None):
    count = len(boards)
    moves = np.asarray(witness['witnesses'])
    assert boards.shape == moves.shape == (count, n*n)
    assert np.isin(moves, [0, 1]).all()
    # Multiply the saved press vectors by the board's toggle matrix over GF(2).
    coords = np.asarray(list(np.ndindex(n, n)))
    matrix = (np.abs(coords[:, None] - coords[None, :]).sum(-1) <= 1).astype(np.uint8)
    errors = np.count_nonzero(((moves.astype(np.uint8) @ matrix) % 2) != boards, axis=1)
    assert errors.tolist() == witness['best']
    when = np.asarray(witness['first'])
    assert when.shape == (count,) and ((1 <= when) & (when <= 2049)).all()
    assert np.array_equal(when <= 2048, errors == 0)
    assert score['total'] == count and score['solved'] == int((errors == 0).sum())
    assert score['mean_best_errors'] == float(errors.mean())
    assert score['by_step'] == {str(i):int((when <= i).sum()) for i in (1,16,64,256,512,1024,2048)}
    if bands is not None:
        assert score['by_band'] == [int(((errors == 0) & (bands == i)).sum()) for i in range(4)]


def cut(assignment, edges):
    a = assignment.to(torch.long)
    assert a.ndim == 1 and ((a == 0) | (a == 1)).all()
    u, v, w = edges
    return int(torch.dot(w.long(), (a[u] - a[v]).abs()))


def tensor(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def panel(path, expected):
    x = np.load(path, allow_pickle=False)
    assert hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() == expected
    return x


def audit(spec, counts):
    root = Path(spec['base'])
    assert digest(root/'release.tar.gz') == spec['sha256']
    lights = spec['kind'] == 'lights'
    if lights:
        cfg = spec['config']
        inputs = cfg['inputs']
        native = Path(cfg['training_root'])/'inputs/lights5/test'
        panels = {5: panel(native/'inputs.npy', inputs['test_sha256']),
                  7: panel(Path(cfg['scale_inputs'])/'lights7.npy', inputs['transfer_sha256'])}
        bands = panel(native/'strata.npy', cfg['splits']['test']['strata_sha256'])
    else:
        data = spec['inputs']
        edges = {}
        for graph in spec['graphs']:
            path = Path(data['folder'])/(graph + '_edges.pt')
            assert digest(path) == data['files'][graph]['edge_sha256']
            edges[graph] = tensor(path)
    for worker in spec['workers']:
        lane = root/worker['name']
        status = load(lane/'status.json')
        assert status['job_id'] == worker['id'] and status['status'] == 'done' and status['exit_code'] == 0
        assert status['experiment_id'] == spec['campaign'] + '_' + worker['name']
        result = load(lane/'results.json')
        assert canonical(result) == worker['results_digest'] and result['verified']
        assert result['completed'] == len(worker['cases']) == status['metrics']['arms_completed']
        for case, row in zip(worker['cases'], result['runs'], strict=True):
            if lights:
                folder = lane/'{label}_{method}_{form}_{seed}'.format(**case)
                assert all(row[k] == v for k,v in case.items())
                assert row['updates'] == 4096 and row['validation_sha256'] == inputs['valid_sha256']
                assert row['checkpoint'] == str(folder/'best.pt')
                assert row['checkpoint_sha256'] == digest(folder/'best.pt')
                assert row['validation_trace_sha256'] == digest(folder/'validation.json')
                assert load(folder/'selection_lock.json') == {k:v for k,v in row.items() if k != 'scores'}
                selection(load(folder/'validation.json'), [64, *range(256,4097,256)],
                          row['selected_update'], row['validation_loss'])
                history = load(folder/'progress.json')
                assert [s['update'] for s in history] == [1, *range(64,4097,64)]
                assert history[0]['grad_norm'] > 0 and history[-1]['zero_grad_steps'] == row['zero_grad_steps']
                assert all(math.isfinite(s['grad_norm']) and math.isfinite(s['train_loss']) for s in history)
                assert all(0 <= b['zero_grad_steps'] - a['zero_grad_steps'] <= b['update'] - a['update']
                           for a,b in zip(history,history[1:]))
                for n, boards in panels.items():
                    replay(boards, load(folder/f'boards_{n}.json'), n, row['scores'][str(n)], bands if n == 5 else None)
                    counts['boards'] += len(boards)
                counts['lights'] += 1
            else:
                assert [row[k] for k in ('method','form','seed')] == case
                folder = lane/'{}_{}_{}'.format(*case)
                assert row['validation_sha256'] == data['files']['maxcut_100_test']['sha256']
                assert row['sha256'] == digest(folder/'best.pt')
                assert load(folder/'locked_checkpoint.json') == {k:v for k,v in row.items() if k != 'gset'}
                selection(load(folder/'validation.json'), range(10,5001,10), row['epoch'], row['validation_loss'])
                saved = load(folder/'gset.json')
                assert set(row['gset']) == set(saved) == set(edges)
                for graph, e in edges.items():
                    v = tensor(folder/(graph+'_assignment.pt'))
                    assert len(v) == data['files'][graph]['shape'][1]
                    g = saved[graph]
                    assert g['starts'] == len(g['per_start_best']) == 20 and g['seconds'] == 180 and g['steps'] > 0
                    assert cut(v,e) == row['gset'][graph] == g['cut'] == max(g['per_start_best'])
                    counts['cuts'] += 1
                counts['maxcut'] += 1
            counts['arms_completed'] += 1
            report_metrics(counts.copy(), stage='verified_' + spec['kind'] + '_' + worker['name'])


def main():
    torch.set_num_threads(1)
    spec = load(HERE/'parents.json')
    counts = dict(lights=0, maxcut=0, boards=0, cuts=0, arms_completed=0)
    for item in spec:
        audit(item, counts)
    assert counts == dict(lights=128, maxcut=30, boards=524288, cuts=1050, arms_completed=158)
    atomic_json(Path(os.environ['EXPERIMENT_RUN_ROOT'])/'results.json',
                dict(verified=True, counts=counts, parents_sha256=digest(HERE/'parents.json')))
    report_metrics(counts, stage='verified_both_studies')


if __name__ == '__main__':
    main()

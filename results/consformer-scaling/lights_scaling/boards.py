"""Extend the 5x5 training split while preserving the earlier evaluation panels."""
from pathlib import Path
import json
import numpy as np

from data import BANDS, historical, lights
from problems import fingerprint, orbit, partition
from verify_inputs import chase
from expmon.reporter import atomic_json, report_metrics

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'config.json').read_text())
ORIGINAL = Path(CONFIG['training_root']) / 'inputs' / 'lights5'
EXPANDED = 131072
BASE = 32768


def original(split):
    meta = CONFIG['splits'][split]
    path = ORIGINAL / split
    boards = np.load(path / 'inputs.npy', allow_pickle=False)
    labels = np.load(path / 'strata.npy', allow_pickle=False)
    assert len(boards) == meta['count'] and fingerprint(boards) == meta['input_sha256']
    assert fingerprint(labels) == meta['strata_sha256']
    return boards, labels


def transfer():
    boards = np.load(Path(CONFIG['scale_inputs']) / 'lights7.npy', allow_pickle=False)
    assert fingerprint(boards) == CONFIG['scale_digests']['lights7']
    assert boards.shape == (2048, 49)
    return boards


def canonical(boards):
    return {orbit(board.reshape(5, 5).astype(np.uint8)) for board in boards}


def schedule(labels, count, seed):
    # Each permutation of the original band labels gives one 512-update block.
    # Shuffle within bands independently, exhausting the pool before reusing boards.
    generator = np.random.default_rng(seed + 6710)
    bands = np.concatenate([generator.permutation(labels[:BASE]) for _ in range(8)])
    indices = np.empty(len(bands), dtype=np.int64)
    for band in range(4):
        members = np.flatnonzero(labels[:count] == band)
        slots = np.flatnonzero(bands == band)
        repeats = (len(slots) + len(members) - 1) // len(members)
        rng = np.random.default_rng(seed + 9800 + band)
        indices[slots] = np.concatenate([rng.permutation(members) for _ in range(repeats)])[:len(slots)]
    assert len(np.unique(indices)) == count and np.array_equal(bands, labels[indices])
    assert len(indices) == CONFIG['updates'] * CONFIG['batch']
    return indices


def build(path):
    train, bands = original('train')
    valid, _ = original('validation')
    test, _ = original('test')
    assert len(train) == BASE
    excluded = historical('lights5', CONFIG)
    for split, boards in [('train', train), ('validation', valid), ('test', test)]:
        keys = canonical(boards)
        assert len(keys) == len(boards) and not (excluded & keys)
        assert all(partition(k, 'prospective-lights5-v1') == split for k in keys)
        excluded.update(keys)
    report_metrics({'original_boards': BASE}, stage='generating_fresh_training_boards')
    extra, strata, _ = lights('lights5', 'train', excluded, [0, 0, 50176, 48128],
                              np.random.default_rng(781403))
    boards = np.concatenate([train, np.asarray(extra, dtype=np.int64)])
    labels = np.concatenate([bands, np.asarray(strata, dtype=np.int64)])
    keys = canonical(boards[BASE:])
    assert len(keys) == EXPANDED - BASE and not (keys & excluded)
    assert all(partition(k, 'prospective-lights5-v1') == 'train' for k in keys)
    assert len(boards) == EXPANDED
    report_metrics({'training_boards': len(boards)}, stage='independent_solvability_audit')
    for block in np.array_split(np.arange(len(boards)), 32):
        ways, minimum = chase(boards[block], 5)
        low, high = np.asarray(BANDS['lights5'])[labels[block]].T
        assert (ways == 4).all() and ((low <= minimum) & (minimum <= high)).all()
    assert (chase(transfer(), 7)[0] == 1).all()
    meta = dict(train_count=len(boards), train_sha256=fingerprint(boards),
                labels_sha256=fingerprint(labels), counts=np.bincount(labels).tolist(),
                train_test_orbit_overlap=0, valid_sha256=fingerprint(valid),
                test_sha256=fingerprint(test), transfer_sha256=CONFIG['scale_digests']['lights7'],
                schedules={})
    for seed in CONFIG['seeds']:
        small = schedule(labels, BASE, seed)
        large = schedule(labels, EXPANDED, seed)
        assert np.array_equal(labels[small], labels[large])
        meta['schedules'][str(seed)] = {str(BASE): fingerprint(small), str(EXPANDED): fingerprint(large)}
    np.save(path / 'training.npy', boards, allow_pickle=False)
    np.save(path / 'bands.npy', labels, allow_pickle=False)
    atomic_json(path / 'inputs.json', meta)
    return meta


def load_training(path, meta):
    boards = np.load(path / 'training.npy', allow_pickle=False)
    labels = np.load(path / 'bands.npy', allow_pickle=False)
    assert fingerprint(boards) == meta['train_sha256']
    assert fingerprint(labels) == meta['labels_sha256']
    assert fingerprint(boards[:BASE]) == CONFIG['splits']['train']['input_sha256']
    return boards, labels

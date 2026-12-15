"""
The problems of the paper, as cpmpy models.

    sudoku.py, graph_coloring.py   Experiment 1 (datasets of the original ConsFormer, see README, Data)
    the other modules              Experiment 2: CSPLib problems and puzzles, in CSPLIB_PROBLEMS below

Each module of Experiment 2 is a cpmpy model equivalent to the original one, where the constraints the method does not
support (see docs/LIMITATIONS.md) are rewritten into supported ones (each module's docstring lists its rewrites).

In run_csplib.py, problem "<name>-<size>", e.g. "nonogram-4": CSPLIB_PROBLEMS[name](size) gives (train models, test models).
The puzzles with data (nonogram, minesweeper) are generated at random, from seed 0 (train) and seed 1 (test). Puzzles
without any free variable (every variable fixed by a constraint x == constant, e.g. the empty 2x2 nonogram) are discarded:
there is nothing to predict, so their loss has no gradient and training fails on them.
"""
import copy

import numpy as np
from cpmpy.transformations.get_variables import get_variables
from cpmpy.transformations.normalize import toplevel_list

from generic_consformer.instance import assignment

from . import all_interval, magic_sequence, minesweeper, nonogram, social_golfers

# Generated puzzles: number of instances, and their parameters
N_TRAIN, N_TEST = 512*8, 500
STATIC_N_TEST = 500                # static problems (a single model): copies of the test model, each solved from its own random start
NONOGRAM_FILL_RATE = 0.5          # probability that a cell of the hidden board is shaded
MINESWEEPER_BOMB_RATE = 0.2       # probability of a mine in each cell
MINESWEEPER_REVEAL_RATE = 0.6     # probability that a cell without a mine shows its number


def _same_model(get_model):
    """A single model (no data): the same for training, STATIC_N_TEST copies for testing."""
    return lambda size: ([get_model(size)], [get_model(size) for _ in range(STATIC_N_TEST)])


def _social_golfers(size):
    """size: (n_weeks, n_groups, group_size). A single model, as _same_model."""
    n_weeks, n_groups, group_size = size
    models = [social_golfers.social_golfers(n_weeks, n_groups, group_size)]
    return models, [copy.deepcopy(models[0]) for _ in range(STATIC_N_TEST)]


def _has_free_variable(model):
    """Whether a variable of model is not fixed by a top-level constraint x == constant (instance.assignment, as the
    consformer pre-assigns them), i.e. whether the consformer has something to predict."""
    fixed = {fix[0] for fix in map(assignment, toplevel_list(model.constraints)) if fix is not None}
    return any(v not in fixed for v in get_variables(model.constraints))


def _keep_free(generate, n, name, size):
    """The first n models with a free variable among those generate() gives, one at a time."""
    models = []
    for _ in range(100 * n):
        model = generate()
        if _has_free_variable(model):
            models.append(model)
            if len(models) == n:
                return models
    raise ValueError(f"{name}-{size}: too few random puzzles with a free variable (the size is too small)")


def _nonograms(module):
    """Random puzzles of a nonogram module."""
    def load(size):
        def puzzles(n, seed):
            rng = np.random.default_rng(seed)
            return _keep_free(lambda: module.get_model(*module.random_rules(size, NONOGRAM_FILL_RATE, rng)), n, "nonogram", size)
        return puzzles(N_TRAIN, 0), puzzles(N_TEST, 1)
    return load


def _minesweepers(size):
    def games(n, seed):
        seeds = iter(range(seed, 2 ** 31, 2))  # one game per seed: even seeds for training, odd ones for testing
        return _keep_free(lambda: minesweeper.get_model(minesweeper.generate_games(
            size, MINESWEEPER_BOMB_RATE, 1, MINESWEEPER_REVEAL_RATE, next(seeds))[0]), n, "minesweeper", size)
    return games(N_TRAIN, 0), games(N_TEST, 1)


CSPLIB_PROBLEMS = {
    "social-golfers": _social_golfers,                        # size: (n_weeks, n_groups, group_size)
    "magic-sequence": _same_model(magic_sequence.get_model),  # size: length of the sequence
    "all-interval": _same_model(all_interval.get_model),      # size: length of the series
    "nonogram": _nonograms(nonogram),                         # size: side of the board
    "minesweeper": _minesweepers,                             # size: side of the board
}

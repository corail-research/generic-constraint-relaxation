"""
Other examples of cpmpy/examples (CSPs), written explicitly for the consformer: each module is a cpmpy model equivalent to
the original one, where the constraints the consformer does not support (see LIMITATIONS.md) are rewritten into supported
ones (each module's docstring lists its rewrites).

In main.py, problem "<name>-<size>", e.g. "nonogram-8": OTHER_EXAMPLES[name](size) gives (train models, test models).
The puzzles with data (nonogram, minesweeper) are generated at random, from seed 0 (train) and seed 1 (test). Puzzles
without any free variable (every variable fixed by a constraint x == constant, e.g. the empty 2x2 nonogram) are discarded:
there is nothing to predict, so their loss has no gradient and training fails on them.
"""
import numpy as np
from cpmpy.transformations.get_variables import get_variables
from cpmpy.transformations.normalize import toplevel_list

from ...instance import assignment

from . import all_interval, langford, magic_sequence, magic_sequence_count, minesweeper, nonogram, nonogram_lengths, nonogram_regular, nonogram_sep

# Generated puzzles: number of instances, and their parameters
N_TRAIN, N_TEST = 512*20, 32
NONOGRAM_FILL_RATE = 0.5          # probability that a cell of the hidden board is shaded
MINESWEEPER_BOMB_RATE = 0.2       # probability of a mine in each cell
MINESWEEPER_REVEAL_RATE = 0.6     # probability that a cell without a mine shows its number


def _same_model(get_model):
    """A single model (no data): the same for training and testing."""
    return lambda size: ([get_model(size)], [get_model(size)])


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
    """Random puzzles of a nonogram module (nonogram or nonogram_regular: the same puzzles for the same seed)."""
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


OTHER_EXAMPLES = {
    "nonogram": _nonograms(nonogram),                    # size: side of the board
    "nonogram-regular": _nonograms(nonogram_regular),    # the same, with Regular (see nonogram_regular.py)
    "nonogram-lengths": _nonograms(nonogram_lengths),    # the same, with the block lengths as fixed variables
    "nonogram-sep": _nonograms(nonogram_sep),            # the same, with the clues as fixed tokens and separators (constants.SEP_TOKENS)
    "minesweeper": _minesweepers,                        # size: side of the board
    "magic-sequence": _same_model(magic_sequence.get_model),  # size: length of the sequence
    "magic-sequence-count": _same_model(magic_sequence_count.get_model),  # the same, with Count
    "all-interval": _same_model(all_interval.get_model),      # size: length of the series
    "langford": _same_model(langford.get_model),              # size: k, number of integers (k mod 4 in {0, 3})
}

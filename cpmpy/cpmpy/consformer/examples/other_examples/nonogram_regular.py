"""
    Nonogram in CPMpy

    Problem 012 on CSPlib
    https://www.csplib.org/Problems/prob012/

    Nonograms are a popular puzzle, which goes by different names in different countries.
    Solvers have to shade in squares in a grid so that blocks of consecutive shaded squares satisfy constraints given for each row and column.
    Constraints typically indicate the sequence of shaded blocks (e.g. 3,1,2 means that there is a block of 3, then a gap of unspecified size, a block of length 1, another gap, and then a block of length 2).

    Based on model by Hakank

    Model created by Ignace Bleukx, ignace.bleukx@kuleuven.be

Consformer version of cpmpy/examples/csplib/prob012_nonogram.py, with cpmpy's global constraint Regular (for comparison
with nonogram.py, which models the patterns with start variables): the original posts the same automaton with OR-tools'
native AddAutomaton, which is not a cpmpy constraint. NOT SUPPORTED by the consformer: cpmpy decomposes Regular with
free state variables (only constrained by Table constraints, never defined), which the instance rejects ("un-definable
(cycle or free aux var)", see LIMITATIONS.md).
With a generator of random puzzles: a random board (each cell shaded with probability fill_rate), and its rules.
Size: the side of the square board.
"""
import cpmpy as cp
import numpy as np


def get_model(row_rules, col_rules):
    n_rows, n_cols = len(row_rules), len(col_rules)
    board = cp.intvar(0, 1, shape=(n_rows, n_cols), name="board")

    model = cp.Model()
    # patterns of each row must be correct
    for r, pattern in enumerate(row_rules):
        automaton_func, final_states = transition_function(pattern)
        model += cp.Regular(board[r], automaton_func, 0, final_states)

    # patterns of each column must be correct
    for c, pattern in enumerate(col_rules):
        automaton_func, final_states = transition_function(pattern)
        model += cp.Regular(board[:, c], automaton_func, 0, final_states)

    return model


def transition_function(pattern):
    """
        Pattern is a vector containing the lengths of blocks with value 1
    """
    func = []
    n_states = 0
    for block_length in pattern:
        if block_length == 0:
            continue
        func += [(n_states, 0, n_states)]
        for _ in range(block_length):
            func += [(n_states, 1, n_states+1)]
            n_states += 1

        func += [(n_states, 0, n_states+1)]
        n_states += 1

    func += [(n_states, 0, n_states)]
    # line can end with 0 or 1
    return func, [n_states-1,n_states]


def random_rules(size, fill_rate=0.5, rng=None):
    """Row and column rules of a random size x size board, each cell shaded with probability fill_rate."""
    rng = np.random.default_rng() if rng is None else rng
    board = rng.random((size, size)) < fill_rate

    def pattern(line):
        lengths, run = [], 0
        for v in line:
            if v:
                run += 1
            elif run:
                lengths.append(run)
                run = 0
        return lengths + [run] if run else lengths

    return [pattern(row) for row in board], [pattern(col) for col in board.T]

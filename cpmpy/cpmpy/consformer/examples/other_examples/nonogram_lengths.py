"""
    Nonogram in CPMpy

    Problem 012 on CSPlib
    https://www.csplib.org/Problems/prob012/

    Nonograms are a popular puzzle, which goes by different names in different countries.
    Solvers have to shade in squares in a grid so that blocks of consecutive shaded squares satisfy constraints given for each row and column.
    Constraints typically indicate the sequence of shaded blocks (e.g. 3,1,2 means that there is a block of 3, then a gap of unspecified size, a block of length 1, another gap, and then a block of length 2).

    Based on model by Hakank

    Model created by Ignace Bleukx, ignace.bleukx@kuleuven.be

Consformer version of cpmpy/examples/csplib/prob012_nonogram.py, as nonogram.py (a start variable per block), with the
length of each block as a variable fixed by a constraint length == l, used in place of the constant l. The consformer
gets the constants of the constraints only through the loss: with nonogram.py, the network only sees the lengths through
the cells each start is linked to (and not at all for a single block of length <= half the line). Here each length is a
pre-assigned variable, so the network gets it as the value of a token, linked to its start and to the cells its block
can cover. Equivalent to nonogram.py: replacing each length by its value gives back its constraints.
With a generator of random puzzles: a random board (each cell shaded with probability fill_rate), and its rules.
Size: the side of the square board.
"""
import cpmpy as cp
import numpy as np
from cpmpy.transformations.get_variables import get_variables


def get_model(row_rules, col_rules):
    n_rows, n_cols = len(row_rules), len(col_rules)
    board = cp.intvar(0, 1, shape=(n_rows, n_cols), name="board")

    model = cp.Model()
    # patterns of each row must be correct
    for r, pattern in enumerate(row_rules):
        model += line_pattern(board[r], pattern, f"row{r}")
    # patterns of each column must be correct
    for c, pattern in enumerate(col_rules):
        model += line_pattern(board[:, c], pattern, f"col{c}")
    return model


def line_pattern(cells, pattern, name):
    """
    Constraints of a line (its cells) with pattern, the lengths of its blocks of 1s in order (0s are ignored, as in the
    padded rules of prob012_nonogram.json): block j starts at start[j], its length is length[j], and cell i is 1 iff it
    is in a block.
    """
    blocks = [length for length in pattern if length > 0]
    n = len(cells)
    if not blocks:
        return [cell == 0 for cell in cells]

    # block j fits between the blocks before it and the blocks after it (with a gap of 1 between blocks)
    starts = [cp.intvar(sum(blocks[:j]) + j, n - sum(blocks[j:]) - (len(blocks) - 1 - j), name=f"{name}_start{j}")
              for j in range(len(blocks))]
    # the length of each block, fixed to its value from the pattern
    lengths = [cp.intvar(1, n, name=f"{name}_length{j}") for j in range(len(blocks))]

    constraints = []
    # the blocks are in order, with a gap of at least one cell
    for j in range(len(blocks) - 1):
        constraints.append(starts[j + 1] >= starts[j] + lengths[j] + 1)

    # cell i is 1 iff a block covers it: start <= i < start + length. Comparisons that hold for every value of the start
    # are left out (as in nonogram.py).
    for i, cell in enumerate(cells):
        covers = []
        for start, length, l in zip(starts, lengths, blocks):
            if start.lb > i or start.ub < i - l + 1:
                continue  # the block can never cover cell i
            conditions = ([start <= i] if start.ub > i else []) + ([start + length >= i + 1] if start.lb < i - l + 1 else [])
            if not conditions:  # the block always covers cell i
                covers = None
                break
            covers.append(cp.all(conditions))
        if covers is None:
            constraints.append(cell == 1)
        elif not covers:
            constraints.append(cell == 0)
        else:
            constraints.append(cell == cp.sum(covers))  # at most one block covers a cell

    # the lengths of the pattern, only for the blocks whose length is used above (a block that always covers all its cells
    # only fixes them)
    used = set(get_variables(constraints))
    constraints += [length == l for length, l in zip(lengths, blocks) if length in used]
    return constraints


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

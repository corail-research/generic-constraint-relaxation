"""
Copy of nonogram.py (same constraints, same solutions on the board), with the clues given to the network as tokens, for
constants.SEP_TOKENS (experimental):
- each clue length is a variable fixed with ==, so that the network sees it but never changes it;
- the variable-length groups are delimited by separator variables (fixed to 0), as [SEP] tokens in NLP: a between-variables
  separator "[SEP]" opens the group of each line, an inner separator "[ISEP]" splits its clues from its start variables.
  With SEP_TOKENS, they get their own learned embeddings (see constants.SEP_MARKERS); without it, they are plain fixed tokens.
Sequence (variables ordered by name, natsort): the board cells, then per column then per row
    [SEP] clue .. clue [ISEP] start .. start        (names line_0[SEP], line_1clue{k}, line_2[ISEP], line_3start{j})
Meant for rpe "learned" or "no": the fixed tokens have no constraint graph edge (rpe "mask" would hide them).
Size: the side of the square board.
"""
import cpmpy as cp

from .nonogram import random_rules  # noqa: F401 (same generator, used by _nonograms)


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
    padded rules of prob012_nonogram.json): block j starts at start[j], and cell i is 1 iff it is in a block. Plus the
    tokens of the line: [SEP], its clues, [ISEP], all fixed.
    """
    blocks = [length for length in pattern if length > 0]
    n = len(cells)
    tokens = ([cp.intvar(0, 0, name=f"{name}_0[SEP]") == 0]
              + [cp.intvar(1, n, name=f"{name}_1clue{k}") == length for k, length in enumerate(blocks)]
              + [cp.intvar(0, 0, name=f"{name}_2[ISEP]") == 0])
    if not blocks:
        return tokens + [cell == 0 for cell in cells]

    # block j fits between the blocks before it and the blocks after it (with a gap of 1 between blocks)
    starts = [cp.intvar(sum(blocks[:j]) + j, n - sum(blocks[j:]) - (len(blocks) - 1 - j), name=f"{name}_3start{j}")
              for j in range(len(blocks))]

    constraints = tokens
    # the blocks are in order, with a gap of at least one cell
    for j in range(len(blocks) - 1):
        constraints.append(starts[j + 1] >= starts[j] + blocks[j] + 1)

    # cell i is 1 iff a block covers it: start <= i < start + length. Comparisons that hold for every value of the start
    # are left out (their constant could be outside the domains).
    for i, cell in enumerate(cells):
        covers = []
        for start, length in zip(starts, blocks):
            if start.lb > i or start.ub < i - length + 1:
                continue  # the block can never cover cell i
            conditions = ([start <= i] if start.ub > i else []) + ([start >= i - length + 1] if start.lb < i - length + 1 else [])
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
    return constraints

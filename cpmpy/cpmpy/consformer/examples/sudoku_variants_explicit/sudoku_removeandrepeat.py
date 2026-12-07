import cpmpy as cp
import numpy as np
from itertools import chain

"""
Puzzle source: https://logic-masters.de/Raetselportal/Raetsel/zeigen.php?id=000JUJ

Rules:

- The grid contains the digits 1-6. In each row and column, one digit has been removed, and one digit is repeated.
  Eg: 352156 - 4 has been removed, and 5 is repeated.
- Each digit 1-6 is repeated in exactly one row and one column, and removed in exactly one row and one column.
- Digits joined by an X sum to 10.
- Digits joined by a white dot are consecutive.
- Digits joined by a black dot are in a 1:2 ratio.
- Digits in a cage sum to the clue in the corner.
- Digits on a pink renban form a non-repeating consecutive sequence which can be in any order.
- Digits an equal distance from the central spot on a lavender zipper line sum to the digit on the central spot.

Consformer version of ../sudoku_variants/sudoku_removeandrepeat.py: the same model (same variables, same solutions), with
the constraints the consformer does not support rewritten into equivalent ones (see LIMITATIONS.md):
- white kropki abs(a - b) == 1 -> (a - b == 1) | (b - a == 1)
- renban: AllDifferent and max - min == n - 1  -> AllDifferent and pairwise |a - b| <= n - 1
  (n distinct integers always span at least n - 1, so at most n - 1 means exactly n - 1)
"""


def white_kropki(a, b):
    """
    digits separated by a white dot differ by 1 (originally abs(a-b) == 1)

    Args:
        a (cp.intvar): cpmpy variable representing cell a
        b (cp.intvar): cpmpy variable representing cell b

    Returns:
        cpmpy constraint enforcing the white kropki rule
    """
    return (a - b == 1) | (b - a == 1)

def black_kropki(a, b):
    """
    digits separated by a black dot are in a 1:2 ratio

    Args:
        a (cp.intvar): cpmpy variable representing cell a
        b (cp.intvar): cpmpy variable representing cell b

    Returns:
        cpmpy constraint enforcing the black kropki rule
    """
    return  cp.any([a * 2 == b, a == 2 * b])

def zipper(args):
    """
    equidistant cells from the middle, sum to the value in the value in the middle

    Args:
        args (list): list of cpmpy variables representing the cells in the zipper line

    Returns:
        cpmpy constraint enforcing the zipper rule
    """
    assert len(args) % 2 == 1 # line must have odd length
    mid = len(args) // 2
    return cp.all([args[i] + args[len(args)-1-i] == args[mid] for i in range(mid)])

def X(a, b):
    """
    digits separated by an X sum to 10

    Args:
        a (cp.intvar): cpmpy variable representing cell a
        b (cp.intvar): cpmpy variable representing cell b

    Returns:
        cpmpy constraint enforcing the X rule
    """
    return a + b == 10

def renban(args):
    """
    digits on a pink renban form a set of consecutive non repeating digits:
    different digits, at most len(args) - 1 apart (originally AllDifferent and max - min == len(args) - 1)

    Args:
        args (list): list of cpmpy variables representing the cells in the renban line

    Returns:
        cpmpy constraint enforcing the renban rule
    """
    n = len(args)
    span = []
    for i in range(n):
        for j in range(i + 1, n):
            span += [args[i] - args[j] <= n - 1, args[j] - args[i] <= n - 1]
    return cp.all([cp.AllDifferent(args)] + span)

def cage(args, total):
    """
    digits in a cage sum to the given total
    no all different necessary in this puzzle

    Args:
        args (list): list of cpmpy variables representing the cells in the cage
        total (int): the total sum for the cage
    """
    return cp.sum(args) == total

def duplicate(array, doppel):
    """
    every row and column has one duplicated digit

    Args:
        array (cp.intvar): cpmpy variable representing the cells in the row/column
        doppel (cp.intvar): cpmpy variable representing the duplicated digit

    Returns:
        cpmpy constraint enforcing the duplicate rule
    """
    all_triplets = [[(a, b, c), (a, c, b), (b,c,a)] for idx, a in enumerate(array) for idx2, b in enumerate(array[idx + 1:]) for c in array[idx+idx2+2:]]
    all_triplets = chain.from_iterable(all_triplets)
    # any vars in a pair cannot be equal to a third var
    # pairs implying a decision var blocks multiple pairs from existing
    # we know there will be at least one duplicate because of the removal constraints
    return cp.all([(var1 == var2).implies(cp.all([var1==doppel, var1 != var3])) for var1, var2, var3 in all_triplets])

def missing(array, removed):
    """
    every row and column has one missing digit

    Args:
        array (cp.intvar): cpmpy variable representing the cells in the row/column
        removed (cp.intvar): cpmpy variable representing the removed digit

    Returns:
        cpmpy constraint enforcing the missing rule
    """
    return cp.all([removed != elm for elm in array])


def get_model():
    # sudoku cells
    cells = cp.intvar(1,6, shape=(6,6))
    # duplicates in rows and columns
    duplicate_rs = cp.intvar(1,6, shape=6)
    duplicate_cs = cp.intvar(1,6, shape=6)
    # removals in rows and columns
    removals_rs = cp.intvar(1,6, shape=6)
    removals_cs = cp.intvar(1,6, shape=6)

    m = cp.Model(
        # zipper lines
        zipper(np.concatenate((cells[:,1], [cells[5,0]]))),
        zipper(cells[1,3:]),
        # kropki dots
        black_kropki(cells[0,0], cells[1,0]),
        white_kropki(cells[1,0], cells[2,0]),
        black_kropki(cells[2,0], cells[3,0]),
        black_kropki(cells[5,0], cells[4,0]),
        white_kropki(cells[3,0], cells[3,1]),
        white_kropki(cells[5,1], cells[5,2]),
        white_kropki(cells[3,2], cells[3,3]),
        white_kropki(cells[3,4], cells[3,5]),
        black_kropki(cells[4,2], cells[5,2]),
        black_kropki(cells[3,3], cells[4,3]),
        black_kropki(cells[2,4], cells[2,5]),
        # killer cages
        cage(cells[:,5], 19),
        cage(cells[4:,4], 7),
        # Xes
        X(cells[0,1], cells[0,2]),
        X(cells[0,2], cells[1,2]),
        X(cells[0,3], cells[1,3]),
        X(cells[0,3], cells[0,4]),
        # renban
        renban(cells[2, 1:]),
        # one duplicate in each row and column
        cp.all(duplicate(cells[i, :], duplicate_rs[i]) for i in range(duplicate_rs.shape[0])),
        cp.all(duplicate(cells[:,i], duplicate_cs[i]) for i in range(duplicate_cs.shape[0])),
        # one removed from each row and column
        cp.all(missing(cells[i,:], removals_rs[i]) for i in range(removals_rs.shape[0])),
        cp.all(missing(cells[:,i], removals_cs[i]) for i in range(removals_cs.shape[0])),
        # all removals and repeats should be unique for each row and column
        cp.AllDifferent(duplicate_rs),
        cp.AllDifferent(duplicate_cs),
        cp.AllDifferent(removals_rs),
        cp.AllDifferent(removals_cs)

    )

    return m

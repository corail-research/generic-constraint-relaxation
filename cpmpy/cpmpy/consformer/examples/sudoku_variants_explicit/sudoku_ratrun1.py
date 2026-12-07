import cpmpy as cp
import numpy as np

"""
Puzzle source: https://logic-masters.de/Raetselportal/Raetsel/zeigen.php?id=000IFI

Rules:

- Normal 6x6 sudoku rules apply;
  fill the grid with the digits 1-6 so that digits don't repeat in a row, column or 3x2 box (marked with dotted lines.)
- AIM OF EXPERIMENT: Finkz the rat must reach the cupcake by finding a path through the maze.
  The path will be a snaking line that passes through the centres of cells, without visiting any cell more than once,
  crossing itself or passing through any thick maze walls.
- As well as moving orthogonally, Finkz may move diagonally if there's a 2x2 space in which to do so,
  but may never pass diagonally through the rounded end / corner of a wall.
- TEST CONSTRAINT: In this experiment, any two cells that are adjacent along the correct path must sum to a prime number.
  Also, all the digits that lie anywhere on the correct path within the same 3x2 sudoku box must sum to a prime number too.

Consformer version of ../sudoku_variants/sudoku_ratrun1.py: the same model (same variables, same solutions), with the
constraints the consformer does not support rewritten into equivalent ones (see LIMITATIONS.md):
- max(path) == path[4,4] -> path[4,4] >= every path cell (path[4,4] is one of them).
- AllDifferentExcept0(path) -> for every pair of cells, both on the path implies different indices.
- or of 3+ literals (next cell among the neighbours, sum among the primes) -> "at least one" written as a sum of literals.
- any([A -> B_p for p]) -> A -> any([B_p for p]) (the same constraint).
- block digits on the path: the products cell * (path != 0) (boolean * integer) -> lookup [0, cell, ..., cell][path].
"""


# givens
# vertical walls
V_WALLS = np.array([[0,1,1,0,0],
                    [1,0,0,0,0],
                    [0,1,0,0,1],
                    [1,0,0,1,0],
                    [0,0,0,0,1],
                    [0,0,0,0,0]])
# horizontal walls
H_WALLS = np.array([[0,0,0,0,0,0],
                    [0,1,1,1,1,0],
                    [0,0,0,0,0,0],
                    [0,1,1,0,1,0],
                    [0,0,0,0,1,0]])
# corners walls (to block diagonal movement and future proofing for puzzles that only include walls just made out of a corner)
C_WALLS = np.array([[1,1,1,1,1],
                    [1,1,1,1,1],
                    [1,1,0,1,1],
                    [1,1,1,1,1],
                    [0,0,0,1,1]])

# all reachable primes when summing 2 digits in range [1,6] or when summing 6 different digits in range [1,6]
PRIMES = [2,3,5,7,11,13,17,19]
PATH_MAX = 36  # path indices are in 0..36, 0 when the cell is not on the path


def any_of(literals):
    """At least one literal is true. With 3+ literals, written as a sum (the consformer only relaxes or/and of two literals)."""
    literals = list(literals)
    return cp.any(literals) if len(literals) <= 2 else cp.sum(literals) >= 1


def get_reachable_neighbours(row, column):
    """
    from a cell get the indices of its reachable neighbours

    Args:
        row (int): row index
        column (int): column index

    Returns:
        list: list of tuples representing the indices of reachable neighbours
    """
    reachable_neighbours = []
    if row != 0:
        if H_WALLS[row-1, column] == 0:
            reachable_neighbours.append([row - 1, column])
        if column != 0:
            if C_WALLS[row-1, column-1] == 0:
                reachable_neighbours.append([row - 1, column - 1])
        if column != 5:
            if C_WALLS[row-1, column] == 0:
                reachable_neighbours.append([row - 1, column + 1])
    if row != 5:
        if H_WALLS[row, column] == 0:
            reachable_neighbours.append([row + 1, column])
        if column != 0:
            if C_WALLS[row, column-1] == 0:
                reachable_neighbours.append([row + 1, column - 1])
        if column != 5:
            if C_WALLS[row, column] == 0:
                reachable_neighbours.append([row + 1, column + 1])
    if column != 0:
        if V_WALLS[row, column-1] == 0:
            reachable_neighbours.append([row, column - 1])
    if column != 5:
        if V_WALLS[row, column] == 0:
            reachable_neighbours.append([row, column + 1])
    return reachable_neighbours

def path_valid(path, cells):
    """Check if the path is valid according to the maze rules."""
    constraints = []
    for r in range(path.shape[0]):
        for c in range(path.shape[0]):
            if (r,c) != (4,4): # cupcake is the end of path
                neighbours = get_reachable_neighbours(r, c)

                # for any pathcell, the next pathcell must always be reachable
                constraints.append((path[r,c] != 0).implies(any_of([path[neighbour[0], neighbour[1]] == path[r,c] + 1 for neighbour in neighbours])))
                # the two must also have a prime sum
                for nr, nc in neighbours:
                    constraints.append(((path[r,c] != 0) & (path[r,c] + 1 == path[nr, nc])).implies(any_of([cells[r,c] + cells[nr, nc] == p for p in PRIMES])))

    return constraints


def on_path_value(cell, path_cell):
    """
    the digit of a cell if it is on the path (path index != 0), else 0
    (originally cell * (path_cell != 0), here a lookup in [0, cell, cell, ..., cell] by the path index)
    """
    return cp.Element([0] + [cell] * PATH_MAX, path_cell)


def prime_block(block, path):
    """
    sum of pathcells in block must be prime

    Args:
        block (list): list of cpmpy variables representing the cells in the block
        path (list): list of cpmpy variables representing the path cells in the block

    Returns:
        cpmpy constraint enforcing the prime sum rule for the block
    """
    return any_of([cp.sum([on_path_value(block[i], path[i]) for i in range(len(block))]) == p for p in PRIMES])


def regroup_to_blocks(grid):
    """
    Regroup the 6x6 grid into its 2x3 blocks.

    Args:
        grid (cp.intvar): cpmpy variable representing the 6x6 sudoku grid

    Returns:
        list: list of lists representing the 2x3 blocks of the sudoku grid
    """
    # Create an empty list to store the blocks
    blocks = [[] for _ in range(6)]

    for row_index in range(6):
        for col_index in range(6):
            # Determine which block the current element belongs to
            block_index = (row_index // 2) * 2 + (col_index // 3)
            # Add the element to the appropriate block
            blocks[block_index].append(grid[row_index][col_index])

    return blocks



def get_model():

    # sudoku cells
    cells = cp.intvar(1,6, shape=(6,6))
    # path indices 0 if not on path else the var indicates at what point the rat passes this cell
    path = cp.intvar(0,PATH_MAX, shape=(6,6))

    path_cells = list(path.flat)
    m = cp.Model(

        # path givens
        path[0,2] == 1,
        # the path ends on the cupcake (originally max(path) == path[4,4])
        [path[4,4] >= p for p in path_cells if p is not path[4,4]],

        # all path indices different, except 0 (originally AllDifferentExcept0(path))
        [((path_cells[i] != 0) & (path_cells[j] != 0)).implies(path_cells[i] != path_cells[j])
         for i in range(len(path_cells)) for j in range(i + 1, len(path_cells))],

        # valid path traversal
        path_valid(path, cells)

    )

    blocks = regroup_to_blocks(cells)

    path_blocks = regroup_to_blocks(path)

    for i in range(cells.shape[0]):
        m += cp.AllDifferent(cells[i,:])
        m += cp.AllDifferent(cells[:,i])
        m += cp.AllDifferent(blocks[i])
        m += prime_block(blocks[i], path_blocks[i])

    return m

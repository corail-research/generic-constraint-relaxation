import cpmpy as cp
import numpy as np


"""
Puzzle source: https://logic-masters.de/Raetselportal/Raetsel/zeigen.php?id=0009KE

Rules:

- Place the numbers from 1 to 9 exactly once in every row, column, and region.
- Each region is orthogonally connected and must be located by the solver.
- An area outlined by dashes is called a killer cage.
  All numbers in a killer cage belong to the same region and sum to the number in the top left corner of the killer cage.

Consformer version of ../sudoku_variants/sudoku_chaos_killer.py: the same model (same variables, same solutions), with the
constraints the consformer does not support rewritten into equivalent ones (see LIMITATIONS.md):
- Unique (value, region) pairs: AllDifferent of the ids (value-1)*9 + region-1 (a weighted sum with two coefficients)
  -> for every pair of cells, same region implies different values.
- One cardinal 1 per region: Count of the products cardinal * (region == r) (boolean * integer)
  -> sum of the cells of region r with cardinal 1.
- Connectivity: or of up to 5 literals -> "at least one" written as a sum of literals.
"""

SIZE = 9


def any_of(literals):
    """At least one literal is true. With 3+ literals, written as a sum (the consformer only relaxes or/and of two literals)."""
    literals = list(literals)
    return cp.any(literals) if len(literals) <= 2 else cp.sum(literals) >= 1


def killer_cage(idxs, values, regions, total):
    """
    the sum of the cells in the cage must equal the total
    all cells in the cage must be in the same region

    Args:
        idxs (np.array): array of indices representing the cells in the cage
        values (cp.intvar): cpmpy variable representing the cell values
        regions (cp.intvar): cpmpy variable representing the cell regions
        total (int): the total sum for the cage

    Returns:
        list: list of cpmpy constraints enforcing the killer cage rules
    """
    constraints = []
    constraints.append(cp.sum([values[r, c] for r,c in idxs]) == total)
    constraints.append(cp.AllEqual([regions[r, c] for r,c in idxs]))
    return constraints

def get_neighbours(r, c):
    """
    from a cell get the indices of its orthogonally adjacent neighbours

    Args:
        r (int): row index
        c (int): column index

    Returns:
        list: list of tuples representing the indices of orthogonally adjacent neighbours
    """
    # a cell must be orthogonally adjacent to a cell in the same region

    # check if on top row
    if r == 0:
        if c == 0:
            return [(r, c+1), (r+1, c)]
        elif c == SIZE-1:
            return [(r, c-1), (r+1, c)]
        else:
            return [(r, c-1), (r, c+1), (r+1, c)]
    # check if on bottom row
    elif r == SIZE-1:
        if c == 0:
            return [(r, c+1), (r-1, c)]
        elif c == SIZE-1:
            return [(r, c-1), (r-1, c)]
        else:
            return [(r, c-1), (r, c+1), (r-1, c)]
    # check if on left column
    elif c == 0:
        return [(r-1, c), (r+1, c), (r, c+1)]
    # check if on right column
    elif c == SIZE-1:
        return [(r-1, c), (r+1, c), (r, c-1)]
    # check if in the middle
    else:
        return [(r-1, c), (r+1, c), (r, c-1), (r, c+1)]


def get_model():
    # sudoku cells
    cell_values = cp.intvar(1,SIZE, shape=(SIZE,SIZE))
    # decision variables for the regions
    cell_regions = cp.intvar(1,SIZE, shape=(SIZE,SIZE))
    # regions cardinals
    region_cardinals = cp.intvar(1,SIZE, shape=(SIZE,SIZE))

    m = cp.Model(
        killer_cage(np.array([[0,0],[0,1],[1,1]]), cell_values, cell_regions, 18),
        killer_cage(np.array([[1,0],[2,0],[2,1]]), cell_values, cell_regions, 8),
        killer_cage(np.array([[3,0],[3,1],[3,2],[2,2],[1,2]]), cell_values, cell_regions, 27),
        killer_cage(np.array([[4,0],[4,1]]), cell_values, cell_regions, 17),
        killer_cage(np.array([[5,0],[5,1]]), cell_values, cell_regions, 8),
        killer_cage(np.array([[1,3],[1,4]]), cell_values, cell_regions, 6),
        killer_cage(np.array([[0,7],[0,8]]), cell_values, cell_regions, 4),
        killer_cage(np.array([[2,3],[3,3],[3,4],[4,3]]), cell_values, cell_regions, 12),
        killer_cage(np.array([[1,5],[2,5],[3,5],[2,4]]), cell_values, cell_regions, 28),
        killer_cage(np.array([[4,4],[4,5],[5,5],[4,6]]), cell_values, cell_regions, 16),
        killer_cage(np.array([[2,8],[3,8]]), cell_values, cell_regions, 15),
        killer_cage(np.array([[3,6],[3,7],[4,7],[4,8]]), cell_values, cell_regions, 17),
        killer_cage(np.array([[6,2],[6,3],[7,3]]), cell_values, cell_regions, 21),
        killer_cage(np.array([[7,2],[8,2]]), cell_values, cell_regions, 5),
        killer_cage(np.array([[8,3],[8,4]]), cell_values, cell_regions, 15),
        killer_cage(np.array([[6,4],[7,4]]), cell_values, cell_regions, 8),
        killer_cage(np.array([[6,5],[7,5],[6,6]]), cell_values, cell_regions, 19),
        killer_cage(np.array([[8,5],[8,6]]), cell_values, cell_regions, 11),
        killer_cage(np.array([[7,6],[7,7],[8,7]]), cell_values, cell_regions, 10),
    )

    for i in range(cell_values.shape[0]):
        m += cp.AllDifferent(cell_values[i,:])
        m += cp.AllDifferent(cell_values[:,i])


    total_cells = SIZE**2
    for i in range(total_cells-1):
        r1 = i // SIZE
        c1 = i % SIZE

        neighbours = get_neighbours(r1, c1)

        # at least one neighbour must be in the same region with a smaller cardinal number or the cell itself must have cardinal number 1; this forces connectedness of regions
        m += any_of([(cell_regions[r1,c1] == cell_regions[r2,c2]) & (region_cardinals[r1, c1] > region_cardinals[r2, c2]) for r2,c2 in neighbours]
                    + [region_cardinals[r1,c1] == 1])



    for r in range(1, SIZE+1):
        # Enforce size for each region
        m += cp.Count(cell_regions, r) == SIZE  # each region must be of size SIZE


    # Every (value, region) pair is unique: two cells in the same region have different values
    # (originally: AllDifferent of the unique ids (value-1)*SIZE + region-1)
    cells = [(i, j) for i in range(SIZE) for j in range(SIZE)]
    for k, (i1, j1) in enumerate(cells):
        for (i2, j2) in cells[k+1:]:
            m += (cell_regions[i1,j1] == cell_regions[i2,j2]).implies(cell_values[i1,j1] != cell_values[i2,j2])
    # Only 1 cell with cardinal number 1 per region
    # (originally: Count of region_cardinals * (cell_regions == r) equal to 1, which holds iff the region is r and the cardinal is 1)
    for r in range(1, SIZE+1):
        m += cp.sum([(cell_regions[i,j] == r) & (region_cardinals[i,j] == 1) for i in range(SIZE) for j in range(SIZE)]) == 1


    # Symmetry breaking for the regions
    # fix top-left and bottom-right region to reduce symmetry
    m += cell_regions[0,0] == 1
    m += cell_regions[SIZE-1, SIZE-1] == SIZE

    return m

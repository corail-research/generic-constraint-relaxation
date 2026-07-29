import numpy as np
from cpmpy.tools.xcsp3 import read_xcsp3

def get_given():
    e = 0 # value for empty cells
    given = np.array([
        [e, e, e,  2, e, 5,  e, e, e],
        [e, 9, e,  e, e, e,  7, 3, e],
        [e, e, 2,  e, e, 9,  e, 6, e],

        [2, e, e,  e, e, e,  4, e, 9],
        [e, e, e,  e, 7, e,  e, e, e],
        [6, e, 9,  e, e, e,  e, e, 1],

        [e, 8, e,  4, e, e,  1, e, e],
        [e, 6, 3,  e, e, e,  e, 8, e],
        [e, e, e,  6, e, 8,  e, e, e]])
    return given


def sudoku_pretty_print(var_dict: dict, var_name: str):
    out = ""
    for r in range(0,9):
        for c in range(0,9):
            # out += str(variables[r,c].value())
            val = var_dict[f"{var_name}[{r}][{c}]"]
            out += str(val)
            out += '* ' if get_given()[r,c] else '  '
            if (c+1) % 3 == 0 and c != 8: # end of block
                out += '| '
        out += '\n'
        if (r+1) % 3 == 0 and r != 8: # end of block
            out += ('-'*9)+'+-'+('-'*9)+'+'+('-'*9)+'\n'
    return out

def solve_sudoku_xcsp3():
    model, cpm_vars = read_xcsp3("consformer/examples/my_test_sudoku.xml")
    n_sols, user_vars = model.solveAll(solver="ortools")
    var_dict = {v.name: v.value() for v in user_vars}

    print("n_solutions:", n_sols, "\n")
    print(sudoku_pretty_print(var_dict, "puzzle"))

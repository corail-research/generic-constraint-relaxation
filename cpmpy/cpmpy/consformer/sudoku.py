from cpmpy.expressions import *
from cpmpy.expressions.variables import NDVarArray
from cpmpy.model import Model

import torch
import pandas as pd
import numpy as np
import random

def build_sudoku_N(dim=3):
    # Variables
    puzzle = intvar(1, dim**2, shape=(dim**2,dim**2), name="puzzle")

    model = Model(
        [AllDifferent(row) for row in puzzle],
        [AllDifferent(col) for col in puzzle.T], # numpy's Transpose
    )

    # Constraints on blocks
    for i in range(0, dim**2, dim):
        for j in range(0, dim**2, dim):
            model += AllDifferent(puzzle[i:i+dim, j:j+dim]) # python's indexing

    return model

def build_sudoku_N_neq(dim=3):
    puzzle = intvar(1, dim**2, shape=(dim**2,dim**2), name="puzzle")

    model = Model(
        [[row[i] != row[j] for i in range(len(row)) for j in range(i)] for row in puzzle],
        [[col[i] != col[j] for i in range(len(col)) for j in range(i)] for col in puzzle.T],
        # [AllDifferent(col) for col in puzzle.T], # numpy's Transpose
    )

    # Constraints on blocks
    for i in range(0, dim**2, dim):
        for j in range(0, dim**2, dim):
            # model += AllDifferent(puzzle[i:i+dim, j:j+dim]) # python's indexing
            block = puzzle[i:i+dim, j:j+dim].flatten()
            model += [block[i_block] != block[j_block] for i_block in range(len(block)) for j_block in range(i_block)]
            # AllDifferent(puzzle[i:i+dim, j:j+dim]) # python's indexing

    return model

def build_static_het_sudoku_N(dim=3):
    assert dim >= 3
    puzzle = []

    for i in range(dim**2):
        puzzle.append([])
        for j in range(dim**2):
            lb = 1
            ub = dim**2

            # modify domains of half of variables
            if random.random() > 0.5: 
                puzzle[-1].append(intvar(lb, ub, shape=1, name=f"puzzle_{i}_{j}"))
                continue

            offset = random.randrange(1, 3) # = 1 through 2 included
            if random.random() > 0.4:
                lb -= offset
            elif random.random() > 0.6667:
                ub += offset
            else:
                if random.random() > 0.5:
                    lb -= offset
                    ub += offset
                else:
                    lb += offset

            puzzle[-1].append(intvar(lb, ub, shape=1, name=f"puzzle_{i}_{j}"))

    puzzle = np.array(puzzle)
    puzzle = NDVarArray(puzzle.shape, dtype=object, buffer=puzzle)
    puzzle._has_subexpr = False


    model = Model(
        [AllDifferent(row) for row in puzzle],
        [AllDifferent(col) for col in puzzle.T], # numpy's Transpose
    )

    # Constraints on blocks
    for i in range(0, dim**2, dim):
        for j in range(0, dim**2, dim):
            model += AllDifferent(puzzle[i:i+dim, j:j+dim]) # python's indexing

    return model

def build_het_sudoku_N(dim, data, data_labels):
    assert dim >= 3
    assert (data.shape[-1] == dim**2 and data_labels.shape[-1] == dim**2)
    puzzle = []

    for i in range(dim**2):
        puzzle.append([])
        for j in range(dim**2):
            true_val = data_labels[i][j]
            lb = 1
            ub = dim**2

            if data[i][j] != 0 or random.random() > 0.4: # restrict ~ half of non-set variables
                puzzle[-1].append(intvar(lb, ub, shape=1, name=f"puzzle_{i}_{j}"))
                continue

            restrict_offset = random.randrange(1, 4) # = 1 through 3 included
            if (true_val >= ub - 2):
                lb += restrict_offset
            elif (true_val <= lb + 2):
                ub -= restrict_offset
            else:
                lb += restrict_offset
                ub -= restrict_offset

            puzzle[-1].append(intvar(lb, ub, shape=1, name=f"puzzle_{i}_{j}"))

    puzzle = np.array(puzzle)
    puzzle = NDVarArray(puzzle.shape, dtype=object, buffer=puzzle)
    puzzle._has_subexpr = False

    model = Model(
        [AllDifferent(row) for row in puzzle],
        [AllDifferent(col) for col in puzzle.T], # numpy's Transpose
    )

    # Constraints on blocks
    for i in range(0, dim**2, dim):
        for j in range(0, dim**2, dim):
            model += AllDifferent(puzzle[i:i+dim, j:j+dim]) # python's indexing

    return model

def build_het_sudoku_N_neq(dim, data, data_labels):
    assert dim >= 3
    assert (data.shape[-1] == dim**2 and data_labels.shape[-1] == dim**2)
    puzzle = []

    for i in range(dim**2):
        puzzle.append([])
        for j in range(dim**2):
            true_val = data_labels[i][j]
            lb = 1
            ub = dim**2

            if data[i][j] != 0 or random.random() > 0.4: # restrict ~ half of non-set variables
                puzzle[-1].append(intvar(lb, ub, shape=1, name=f"puzzle_{i}_{j}"))
                continue

            restrict_offset = random.randrange(1, 4) # = 1 through 3 included
            if (true_val >= ub - 2):
                lb += restrict_offset
            elif (true_val <= lb + 2):
                ub -= restrict_offset
            else:
                lb += restrict_offset
                ub -= restrict_offset

            puzzle[-1].append(intvar(lb, ub, shape=1, name=f"puzzle_{i}_{j}"))

    puzzle = np.array(puzzle)
    puzzle = NDVarArray(puzzle.shape, dtype=object, buffer=puzzle)
    puzzle._has_subexpr = False

    model = Model(
        [[row[i] != row[j] for i in range(len(row)) for j in range(i)] for row in puzzle],
        [[col[i] != col[j] for i in range(len(col)) for j in range(i)] for col in puzzle.T],
        # [AllDifferent(col) for col in puzzle.T], # numpy's Transpose
    )

    # Constraints on blocks
    for i in range(0, dim**2, dim):
        for j in range(0, dim**2, dim):
            # model += AllDifferent(puzzle[i:i+dim, j:j+dim]) # python's indexing
            block = puzzle[i:i+dim, j:j+dim].flatten()
            model += [block[i_block] != block[j_block] for i_block in range(len(block)) for j_block in range(i_block)]
            # AllDifferent(puzzle[i:i+dim, j:j+dim]) # python's indexing

    return model

def build_sudoku_N_no_grid(dim=3):
    # Variables
    puzzle = intvar(1, dim**2, shape=(dim**2,dim**2), name="puzzle")

    model = Model(
        [AllDifferent(row) for row in puzzle],
        [AllDifferent(col) for col in puzzle.T], # numpy's Transpose
    )

    return model

def load_datasets_torch(train_data_path_x: str = "", train_data_path_y: str = "", 
                  test_data_path_x: str = "", test_data_path_y: str = ""):
        # TODO: deal with empty data or None
        # TODO: training procedure to adapt to support any input file / tensor,
        #       instead of having a hardcoded pt path
        with open(train_data_path_x, 'rb') as f:
            train_data = torch.load(f, weights_only=True).to(torch.float32)
        with open(train_data_path_y, 'rb') as f:
            train_data_labels = torch.load(f, weights_only=True).to(torch.float32)
        with open(test_data_path_x, 'rb') as f:
            test_data = torch.load(f, weights_only=True).to(torch.float32)
        with open(test_data_path_y, 'rb') as f:
            test_data_labels = torch.load(f, weights_only=True).to(torch.float32)

        # Take values from onehot, then flatten to (N_batches x N_variables)
        train_data = onehot_to_values(train_data).view(train_data.shape[0], -1)
        train_data_labels = onehot_to_values(train_data_labels).view(train_data_labels.shape[0], -1)
        test_data = onehot_to_values(test_data).view(test_data.shape[0], -1)
        test_data_labels = onehot_to_values(test_data_labels).view(test_data_labels.shape[0], -1)
        return train_data, train_data_labels, test_data, test_data_labels

def load_datasets_csv(csv_path:str, train_proportion=0.8, val_proportion=0.2, has_labels=True):
    csv_data = pd.read_csv(csv_path)
    cutoff = int(train_proportion*len(csv_data))
    val_cutoff = cutoff + int(val_proportion*len(csv_data))
    
    train, train_labels, test, test_labels = None, None, None, None

    # TODO: now: check if needs to be transposed, or if ok
    train = torch.tensor(csv_data.iloc[0:cutoff, 0].map(parse_string_csv).tolist())
    test = torch.tensor(csv_data.iloc[cutoff:val_cutoff, 0].map(parse_string_csv).tolist())

    if has_labels:
        train_labels = torch.tensor(csv_data.iloc[0:cutoff, 1].map(parse_string_csv).tolist())
        test_labels = torch.tensor(csv_data.iloc[cutoff:val_cutoff, 1].map(parse_string_csv).tolist())

    return train, train_labels, test, test_labels

def parse_string_csv(source:str):
    values = []
    for i,c in enumerate(source):
        if c.isdigit():
            val = int(c)
        else:
            val = ord(c) - ord('A') + 10
        values.append(val)
    return values


# TODO: merge all util functions like this one and the inverse one in consformer.py to a single consformer/utils file?
        # because these are mostly problem-agnostic!
def onehot_to_values(dataset):
    # Remove onehot encoding, keeping 0 value as undefined
    # TODO: fix to be adaptive to ub and lb, as well as value representing undefined (None?)
    zeros = torch.zeros(*dataset.shape[:-1], 1, device=dataset.device, dtype=dataset.dtype)
    dataset = torch.cat([zeros, dataset], dim=-1)
    dataset = torch.argmax(dataset, dim=-1).to(torch.long)
    return dataset


def sudoku_pretty_print(var_dict: dict, var_name: str, dim=3, var_inds=None):
    #TODO: adapt pretty print to not call getgiven again, maybe take in a var_inds?
    out = ""
    for r in range(0,dim**2):
        for c in range(0,dim**2):
            val = var_dict[f"{var_name}[{r},{c}]"]
            if dim>=4:
                out += str(val) if val <= 9 else str(chr(ord('A')+val-10))
            else:
                out += str(val)
            out += '* ' if ((var_inds is not None) and var_inds[(dim**2)*r+c]) else '  '
            # out += '  '
            if (c+1) % dim == 0 and c != dim**2-1: # end of block
                out += '| '
        out += '\n'
        if (r+1) % dim == 0 and r != dim**2-1: # end of block
            out += (('-'*dim*3)+'+-') * (dim-1) + ('-'*dim*3)+'\n'
            # out += ('-'*dim**2)+'+-'+('-'*dim**2)+'+'+('-'*dim**2)+'\n'
    print(out)

def sudoku_pretty_print_array(var_list: list, dim=3):
    #TODO: adapt pretty print to not call getgiven again, maybe take in a var_inds?
    out = ""
    for r in range(0,dim**2):
        for c in range(0,dim**2):
            val = var_list[r*dim**2+c]
            if dim>=4:
                out += str(val) if val <= 9 else str(chr(ord('A')+val-10))
            else:
                out += str(val)
            out += '  '
            # out += '  '
            if (c+1) % dim == 0 and c != dim**2-1: # end of block
                out += '| '
        out += '\n'
        if (r+1) % dim == 0 and r != dim**2-1: # end of block
            out += (('-'*dim*3)+'+-') * (dim-1) + ('-'*dim*3)+'\n'
            # out += ('-'*dim**2)+'+-'+('-'*dim**2)+'+'+('-'*dim**2)+'\n'
    print(out)



if __name__ == "__main__":
    # print(sudoku_pretty_print_array([5, 6, 4, 8, 4, 7, 8, 4, 4, 8, 8, 2, 0, 3, 8, 0, 7, 1, 7, 3, 0, 2, 1, 4, 0, 2, 5, 8, 8, 8, 6, 2, 0, 8, 8, 7, 2, 2, 3, 1, 4, 5, 6, 6, 1, 7, 1, 0, 8, 8, 7, 5, 0, 4, 4, 8, 8, 2, 8, 7, 7, 1, 8, 7, 3, 3, 8, 4, 1, 1, 8, 7, 8, 6, 7, 0, 1, 6, 3, 7, 7]))
    print(sudoku_pretty_print_array([4,  2,  5, 15, 12, 10,  8,  9, 13, 16,  6,  7, 11,  1,  3, 14, 10, 11,
          9,  6, 14,  1, 16,  2,  3,  4,  8,  3, 15,  7,  9,  5,  3,  1,  1,  8,
         15,  5,  6,  7,  9, 11, 12,  2,  4, 10, 16, 13, 16, 14,  9,  7, 13,  3,
          4, 11,  5,  1, 15, 10,  2,  8,  6, 12, 11, 15,  8,  3,  1,  9, 10, 12,
         14,  6,  2,  4,  5, 16, 13, 16, 12,  5, 10,  9, 16,  4,  2, 14,  3, 15,
         11, 13,  3,  2,  7,  6,  1, 16, 13,  9,  6, 11,  7, 14, 10,  3,  5, 12,
          5, 15,  4,  8, 14,  6,  4,  2,  5, 15, 13,  3,  7,  8,  9, 16, 12, 11,
          1, 10,  9,  7, 12, 14,  4,  2,  3, 15, 11, 13, 16,  8, 10,  6,  5,  1,
          6, 13, 11, 16,  8,  5,  1, 10,  2,  7,  3,  9, 14, 12, 15,  4,  5,  8,
          3,  1,  7, 14, 12, 16,  6, 10,  4, 15, 13,  9, 11,  2,  2,  4, 15, 10,
         11,  6,  9, 13,  1, 12, 14,  5,  8,  3, 16,  7, 13,  9,  6,  1,  3,  7,
         11, 12,  4,  2, 10, 14, 16,  5,  8, 15,  8,  3, 14,  4,  9, 13, 15,  6,
         16,  5,  1,  1,  7, 10,  2, 11,  7, 10, 16,  5,  2,  8, 14,  1, 15,  3,
         13, 11,  6,  4, 12,  9, 15, 12,  2, 11, 10, 16,  5,  4,  8,  9,  7,  6,
          1, 13, 14,  3], 4))

"""
Sudoku (Experiment 1): the cpmpy models, and the loading of the datasets of the original ConsFormer (see README, Data).

    build_sudoku_N        AllDifferent model (dedicated relaxation of AllDifferent)
    build_sudoku_N_neq    the same with pairwise != (decomposed relaxations)
    load_boards           one-hot boards (.pt) -> values, flattened to (N_boards, N_cells), 0 for an empty cell
"""
from cpmpy.expressions import *
from cpmpy.model import Model

import torch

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
        [[col[i] != col[j] for i in range(len(col)) for j in range(i)] for col in puzzle.T], # numpy's Transpose
    )

    # Constraints on blocks
    for i in range(0, dim**2, dim):
        for j in range(0, dim**2, dim):
            block = puzzle[i:i+dim, j:j+dim].flatten()
            model += [block[i_block] != block[j_block] for i_block in range(len(block)) for j_block in range(i_block)]

    return model

def load_boards(path: str):
    """One-hot boards (.pt) of the original ConsFormer -> values, flattened to (N_boards, N_cells), 0 for an empty cell."""
    with open(path, 'rb') as f:
        boards = torch.load(f, weights_only=True).to(torch.float32)
    # Take values from onehot, then flatten to (N_batches x N_variables)
    return onehot_to_values(boards).view(boards.shape[0], -1)

def onehot_to_values(dataset):
    # Remove onehot encoding, keeping 0 value as undefined
    # TODO: fix to be adaptive to ub and lb, as well as value representing undefined (None?)
    zeros = torch.zeros(*dataset.shape[:-1], 1, device=dataset.device, dtype=dataset.dtype)
    dataset = torch.cat([zeros, dataset], dim=-1)
    dataset = torch.argmax(dataset, dim=-1).to(torch.long)
    return dataset

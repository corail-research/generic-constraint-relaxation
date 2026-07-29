import time
import numpy as np

from cpmpy.solvers.consformer import CPM_consformer
from cpmpy.transformations.get_variables import get_variables
from cpmpy.expressions.core import Comparison

from cpmpy.expressions import *
from cpmpy.model import Model
from natsort import natsorted

import torch
import pandas as pd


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

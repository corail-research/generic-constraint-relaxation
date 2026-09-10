from random import randrange
import torch

from cpmpy.expressions import *
from cpmpy.model import Model

def build_simple_cardinality_models(seq_len=12, domain_size=7, dataset_size=500):
    models = []

    for _ in range(dataset_size):
        vars = [intvar(1, domain_size, name=f"var_{i}") for i in range(seq_len)]
        model = Model()

        occ = [2, 2, 2, 1, 1, 1]
        vals = list(range(1, len(occ)+1))
        model += GlobalCardinalityCount(vars, vals, occ)

        # For more difficulty:
        fixed_idx_1 = randrange(0, seq_len//4)
        fixed_idx_2 = randrange(seq_len//4, 2*(seq_len//4))
        model += vars[fixed_idx_1] == randrange(1, domain_size + 1)
        # if fixed_idx_2 != fixed_idx_1:
        model += vars[fixed_idx_2] == randrange(1, 4)
        
        models.append(model)

    return models

def build_simple_cardinality_models_w_ineq(seq_len=12, domain_size=7, dataset_size=500):
    models = []

    for _ in range(dataset_size):
        vars = [intvar(1, domain_size, name=f"var_{i}") for i in range(seq_len)]
        model = Model()

        occ = [2, 2, 2, 1, 1, 1]
        vals = list(range(1, len(occ)+1))
        model += GlobalCardinalityCount(vars, vals, occ)

        # # For more difficulty:
        # fixed_idx_1 = randrange(0, seq_len//4)
        # fixed_idx_2 = randrange(seq_len//4, 2*(seq_len//4))
        # model += vars[fixed_idx_1] == randrange(1, domain_size + 1)
        # # if fixed_idx_2 != fixed_idx_1:
        # model += vars[fixed_idx_2] == randrange(1, 4)

        model += vars[8] <= vars[9]
        model += vars[10] > vars[9]
        model += vars[11] >= vars[10]

        model += vars[1] >= vars[0]
        model += vars[2] < vars[1]

        model += vars[5] >= vars[4]
        model += vars[6] > vars[5]
        model += vars[7] <= vars[6]
        
        models.append(model)

    return models

def build_cardinality_models(seq_len=12, domain_size=7, dataset_size=500):
    models = []

    for _ in range(dataset_size):
        vars = [intvar(1, domain_size, name=f"var_{i}") for i in range(seq_len)]
        model = Model()

        occ = [2, 2, 2, 1, 1, 1]
        vals = list(range(1, len(occ)+1))
        model += GlobalCardinalityCount(vars, vals, occ)

        # For more difficulty:
        fixed_idx_1 = randrange(0, seq_len//4)
        fixed_idx_2 = randrange(seq_len//4, 2*(seq_len//4))
        model += vars[fixed_idx_1] == randrange(1, domain_size + 1)
        # if fixed_idx_2 != fixed_idx_1:
        model += vars[fixed_idx_2] == randrange(1, 4)
        
        models.append(model)

    return models

def build_grid_cardinality_model(dim=3):
    grid = intvar(1, dim**2-2, shape=(dim**2, dim**2), name=f"grid")
    vals = [1, 2, 3, 4, 5, 6, 7]
    occ = [3, 2, 1, 1, 1, 1, 0]

    model = Model(
        [GlobalCardinalityCount(row, vals, occ) for row in grid],
        [GlobalCardinalityCount(col, vals, occ) for col in grid.T],
    )

    # Constraints on blocks
    for i in range(0, dim**2, dim):
        for j in range(0, dim**2, dim):
            model += GlobalCardinalityCount(grid[i:i+dim, j:j+dim].flatten(), vals, occ)

    return model

def sudoku_to_grid_cardinality_dataset(sudoku_dataset: torch.Tensor):
    dataset = sudoku_dataset.clone()

    dataset[(dataset == 7) + (dataset == 8)] = 1
    dataset[dataset == 9] = 2

    return dataset

from random import randrange
import torch

from cpmpy.expressions import *
from cpmpy.model import Model

def build_simple_heterogenous_models(seq_len=6, dataset_size=500):
    models = []

    for _ in range(dataset_size):
        vars = [intvar(1, 6, name=f"var_{i}") for i in range(seq_len)]
        vars_2 = [intvar(4, 9, name=f"var2_{i}") for i in range(seq_len)]
        var_3 = intvar(11, 12, name="var3")
        var_4 = intvar(11, 12, name="var4")

        model = Model()
        model += AllDifferent(vars)
        model += AllDifferent(vars[:3] + vars_2[:3])
        model += AllDifferent(vars[3:] + vars_2[3:])
        model += var_3 != var_4
        model += var_3 < var_4

        # For more difficulty:
        fixed_idx_1 = randrange(1, 3)
        fixed_idx_2 = randrange(3, 6)
        model += vars[0] == 1
        model += vars[fixed_idx_1] == randrange(1, 6)
        model += vars[fixed_idx_2] == randrange(1, 4)
        
        models.append(model)

    return models


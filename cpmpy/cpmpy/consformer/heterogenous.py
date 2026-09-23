from random import randrange
import torch

from cpmpy.expressions import *
from cpmpy.model import Model

def build_simple_heterogenous_models(seq_len=6, dataset_size=500):
    models = []

    for _ in range(dataset_size):
        vars = [intvar(1, 6, name=f"1_var_{i}") for i in range(seq_len)]
        vars_2 = [intvar(5, 8, name=f"2_var_{i}") for i in range(seq_len)]
        var_3 = intvar(11, 12, name="3_var")
        var_4 = intvar(11, 12, name="4_var")

        model = Model()
        model += AllDifferent(vars)
        model += AllDifferent(vars[:3] + vars_2[:3] + [var_3])
        model += AllDifferent(vars[3:] + vars_2[3:])
        model += var_3 != var_4
        model += var_3 < var_4

        models.append(model)

    return models


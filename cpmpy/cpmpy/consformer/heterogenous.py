from random import randrange
import torch

from cpmpy.expressions import *
from cpmpy.model import Model

def build_simple_heterogenous_models(seq_len=12, dataset_size=500):
    models = []

    for _ in range(dataset_size):
        vars = [intvar(0, 3, name=f"var_{i}") for i in range(seq_len-3)]
        vars2 = [intvar(1, 4, name=f"var2_{i}") for i in range(3)]
        # vars_2 = [intvar(5, 8, name=f"2_var_{i}") for i in range(seq_len)]
        # var_3 = intvar(11, 12, name="3_var")
        # var_4 = intvar(11, 12, name="4_var")

        model = Model()
        model += AllDifferent(vars[:3])
        model += AllDifferentExcept0(vars[5:8])
        # model += Circuit(vars[:3])
        # model += Cumulative(vars[:3], vars[3:6], vars[6:9], vars2, vars2[-1])

        model += vars[1] + vars[2] != vars[2]
        model += vars[3] < (vars[1] + vars[2])
        model += vars[3] != vars[2]
        model += vars[3] == vars2[0]+1
        model += vars[0] == vars2[1]-1
        model += vars[1]+2 == vars2[2]

        models.append(model)

    return models

def build_simple_heterogenous_models_alldiff_w_neq(seq_len=6, dataset_size=500):
    models = []

    for _ in range(dataset_size):
        vars = [intvar(1, 6, name=f"1_var_{i}") for i in range(seq_len)]
        vars_2 = [intvar(5, 8, name=f"2_var_{i}") for i in range(seq_len)]
        var_3 = intvar(11, 12, name="3_var")
        var_4 = intvar(11, 12, name="4_var")

        model = Model()
        # model += AllDifferent(vars)
        # model += AllDifferent(vars[:3] + vars_2[:3] + [var_3])
        # model += AllDifferent(vars[3:] + vars_2[3:])
        model += [vars[i] != vars[j] for i in range(len(vars)) for j in range(i)]
        v = (vars[:3] + vars_2[:3] + [var_3])
        model += [v[i] != v[j] for i in range(len(v)) for j in range(i)]
        v = (vars[3:] + vars_2[3:])
        model += [v[i] != v[j] for i in range(len(v)) for j in range(i)]
        model += var_3 != var_4
        model += var_3 < var_4

        models.append(model)

    return models


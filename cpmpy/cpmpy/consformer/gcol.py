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


def build_gcol(adj_matrices, colors_count):
    models = []
    n_nodes = adj_matrices.shape[-1]

    for adj_mat in adj_matrices:
        nodecolor = [intvar(1, colors_count, name=f"node_{i}") for i in range(n_nodes)]
        model = Model()
        for i in range(adj_mat.shape[0]):
            for j in range(i):
                if adj_mat[i, j] == 1:
                    model += nodecolor[i] != nodecolor[j]
        
        models.append(model)

    return models



def load_adj_mat_torch(train_data_path_x: str = "", test_data_path_x: str = "",
                       train_proportion: float = 1, val_proportion: float = 1):
        with open(train_data_path_x, 'rb') as f:
            graph_adj_mat_train = torch.load(f, weights_only=True).to(torch.float32)
        with open(test_data_path_x, 'rb') as f:
            graph_adj_mat_test = torch.load(f, weights_only=True).to(torch.float32)

        cutoff = int(train_proportion*len(graph_adj_mat_train))
        val_cutoff = int(val_proportion*len(graph_adj_mat_test))

        return graph_adj_mat_train[:cutoff], graph_adj_mat_test[:val_cutoff]

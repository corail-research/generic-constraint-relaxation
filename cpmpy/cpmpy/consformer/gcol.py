import os

from cpmpy.expressions import *
from cpmpy.model import Model
import torch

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



def load_adj_mat_torch(train_data_path_x: str = "", test_data_path_x: str = ""):
        graph_adj_mat_train = torch.tensor([])
        graph_adj_mat_test = torch.tensor([])
        if os.path.exists(train_data_path_x):
            with open(train_data_path_x, 'rb') as f:
                graph_adj_mat_train = torch.load(f, weights_only=True).to(torch.float32)
        if os.path.exists(test_data_path_x):
            with open(test_data_path_x, 'rb') as f:
                graph_adj_mat_test = torch.load(f, weights_only=True).to(torch.float32)

        cutoff = int(train_proportion*len(graph_adj_mat_train))
        val_cutoff = int(val_proportion*len(graph_adj_mat_test))

        return graph_adj_mat_train, graph_adj_mat_test

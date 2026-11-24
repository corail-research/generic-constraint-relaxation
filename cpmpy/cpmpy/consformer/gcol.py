import os

from cpmpy.expressions import *
from cpmpy.model import Model
import torch

def build_gcol(adj_matrices, colors_count):
    models = []
    n_nodes = adj_matrices.shape[-1]

    for idx, adj_mat in enumerate(adj_matrices):
        nodecolor = [intvar(1, colors_count, name=f"node_{i}") for i in range(n_nodes)]
        model = Model()
        for i in range(adj_mat.shape[0]):
            for j in range(i):
                if adj_mat[i, j] == 1:
                    model += nodecolor[i] != nodecolor[j]


        # model += nodecolor[0] == 3
        # model += 5-nodecolor[1] == 3


        # if idx in range(10, 31):
        #     # model += nodecolor[47] == 3
        #     # model += nodecolor[48] == 4
        #     for tmp in range(30):
        #         model += nodecolor[tmp] == 3
        
        models.append(model)

    return models

def build_gcol_decomp_5c(adj_matrices, colors_count):
    models = []
    n_nodes = adj_matrices.shape[-1]

    for idx, adj_mat in enumerate(adj_matrices):
        nodecolor = [intvar(1, colors_count, name=f"node_{i}") for i in range(n_nodes)]
        model = Model()
        for i in range(adj_mat.shape[0]):
            for j in range(i):
                if adj_mat[i, j] == 1:
                    model += ((not (nodecolor[i] == 0 and nodecolor[j] == 0))
                              and (not (nodecolor[i] == 1 and nodecolor[j] == 1))
                              and (not (nodecolor[i] == 2 and nodecolor[j] == 2))
                              and (not (nodecolor[i] == 3 and nodecolor[j] == 3))
                              and (not (nodecolor[i] == 4 and nodecolor[j] == 4)))


        # model += nodecolor[0] == 3
        # model += 5-nodecolor[1] == 3


        # if idx in range(10, 31):
        #     # model += nodecolor[47] == 3
        #     # model += nodecolor[48] == 4
        #     for tmp in range(30):
        #         model += nodecolor[tmp] == 3
        
        models.append(model)

    return models


def load_adj_mat_torch(train_data_path_x: str = "", test_data_path_x: str = ""):
        graph_adj_mat_train = torch.tensor([])
        graph_adj_mat_test = torch.tensor([])
        if os.path.exists(train_data_path_x):
            with open(train_data_path_x, 'rb') as f:
                graph_adj_mat_train = torch.load(f, weights_only=True).to(torch.float32)[:100]
        if os.path.exists(test_data_path_x):
            with open(test_data_path_x, 'rb') as f:
                graph_adj_mat_test = torch.load(f, weights_only=True).to(torch.float32)[:50]

        return graph_adj_mat_train, graph_adj_mat_test

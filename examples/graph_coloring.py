"""
Graph coloring (Experiment 1): the cpmpy models (one per graph, a != per edge), and the loading of the adjacency matrices
of the original ConsFormer datasets (see README, Data).
"""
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
        models.append(model)

    return models


def load_adj_matrices(path: str):
    """Adjacency matrices (.pt) of the original ConsFormer, (N_graphs, N_vertices, N_vertices)."""
    with open(path, 'rb') as f:
        return torch.load(f, weights_only=True).to(torch.float32)

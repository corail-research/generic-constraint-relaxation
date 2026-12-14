"""Compile decomposed AllDifferent scopes once, preserving CPMpy edge order."""

import numpy as np
import torch
from cpmpy.consformer.benchmark.validate import build_instance

from cpmpy import AllDifferent, Model, intvar


def compile_model(model):
    instance = build_instance("AllDifferent (decomposed)", model.constraints)
    if (
        set(instance.edges) != {"!="}
        or set(instance.edges["!="]) != {(0, 0)}
        or instance.global_cons
        or instance.n_bool_cols
        or instance.n_int_rows != instance.var_count
        or instance.builder_ops
    ):
        raise ValueError(
            "Unexpected compiled constraint or auxiliary variable while compiling graph edges"
        )
    return instance


def coloring_model(graph, colors):
    """A triangle is one AllDifferent; the other edges are binary AllDifferent declarations."""
    n = len(graph)
    x = intvar(1, colors, shape=(n,), name="color")
    adjacent = [set(row.nonzero()[0].tolist()) for row in graph]
    scopes = []
    for u in range(n):
        for v in sorted(adjacent[u]):
            if v not in adjacent[u]:
                continue
            shared = adjacent[u] & adjacent[v]
            adjacent[u].remove(v)
            adjacent[v].remove(u)
            if shared:
                w = min(shared)
                adjacent[u].remove(w)
                adjacent[v].remove(w)
                adjacent[w].difference_update((u, v))
                scopes.append(AllDifferent(x[u], x[v], x[w]))
            else:
                scopes.append(AllDifferent(x[u], x[v]))
    return Model(scopes), {v.name: i for i, v in enumerate(x)}


def compile_coloring(graph, colors):
    graph = np.asarray(graph, dtype=bool)
    if (
        graph.ndim != 2
        or graph.shape[0] != graph.shape[1]
        or graph.diagonal().any()
        or not np.array_equal(graph, graph.T)
    ):
        raise ValueError("Coloring expects a symmetric, loop-free graph")
    model, vertex_ids = coloring_model(graph, colors)
    if not model.constraints:
        return np.empty((2, 0), dtype=np.int32)
    instance = compile_model(model)
    if (instance.aug_merged_domain_min, instance.aug_merged_domain_size) != (1, colors):
        raise ValueError("Compiler color domain differs from the requested color count")
    vertices = np.array([vertex_ids[v.name] for v in instance.var_list], dtype=np.int32)
    operands = instance.edges["!="][0, 0]
    if operands["lneg"].any() or operands["rneg"].any():
        raise ValueError("Unexpected negated integer operand")
    pairs = np.stack([operands[side].cpu().numpy() for side in ("lhs", "rhs")]).astype(np.int32)
    # Compare the compiler's edge set in the original vertex numbering to the independent input.
    u, v = vertices[pairs]
    if (
        len(u) != np.count_nonzero(graph) // 2
        or not graph[u, v].all()
        or len(np.unique(np.minimum(u, v) * np.int64(len(graph)) + np.maximum(u, v))) != len(u)
    ):
        raise ValueError("Decomposed AllDifferent constraints changed the input coloring graph")
    return vertices[pairs]


def graph_batch(rows, ids, colors, device):
    raw = rows[ids]
    graphs = [compile_coloring(g.numpy(), colors) for g in raw]
    endpoints = np.concatenate(graphs, axis=1)
    batch = np.repeat(np.arange(len(graphs)), [e.shape[1] for e in graphs])
    edges = tuple(torch.as_tensor(v, dtype=torch.long, device=device) for v in (batch, *endpoints))
    return raw.to(device), edges

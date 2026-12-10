"""Compile declarative GNN constraints and evaluate their Product loss with the pinned CPMpy fork."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
import torch
from cpmpy import AllDifferent, Model, intvar
from data import digest
from cpmpy.consformer.benchmark.validate import build_instance
from cpmpy.consformer.model.criterion import build_augmented_predictions_batched, calculate_parallel_loss

# The fork's explicit build_instance configuration that decomposes AllDifferent.
RELAXATIONS = {"godel": (0, False), "lukasiewicz": (1, False), "product": (2, False), "product_neglog": (2, True)}
DECOMPOSE = "AllDifferent (decomposed)"
SOURCE_METHOD = "cpmpy-alldifferent-product-v1"


def compile_model(model):
    instance = build_instance(DECOMPOSE, model.constraints)
    if (set(instance.edges) != {"!="} or set(instance.edges["!="]) != {(0, 0)}
            or instance.global_cons or instance.n_bool_cols or instance.n_int_rows != instance.var_count
            or instance.builder_ops):
        raise ValueError("Unexpected compiled constraint or auxiliary variable in the paired GNN problems")
    return instance


def coloring_model(graph, colors):
    """A triangle is one AllDifferent; the other edges are binary AllDifferent declarations."""
    n = len(graph)
    x = intvar(1, colors, shape=(n,), name="color")
    adjacent = [set(row.nonzero()[0].tolist()) for row in graph]
    scopes = []
    triangles = 0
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
                triangles += 1
            else:
                scopes.append(AllDifferent(x[u], x[v]))
    return Model(scopes), {v.name: i for i, v in enumerate(x)}, triangles


def compile_coloring(graph, colors):
    graph = np.asarray(graph, dtype=bool)
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1] or graph.diagonal().any() or not np.array_equal(graph, graph.T):
        raise ValueError("Coloring expects a symmetric, loop-free graph")
    model, vertex_ids, triangles = coloring_model(graph, colors)
    if not model.constraints:
        return np.array([], dtype=np.int32), np.empty((2, 0), dtype=np.int32), 0
    instance = compile_model(model)
    if (instance.aug_merged_domain_min, instance.aug_merged_domain_size) != (1, colors):
        raise ValueError("Compiler color domain differs from the GNN alphabet")
    vertices = np.array([vertex_ids[v.name] for v in instance.var_list], dtype=np.int32)
    operands = instance.edges["!="][0, 0]
    if operands["lneg"].any() or operands["rneg"].any():
        raise ValueError("Unexpected negated integer operand")
    pairs = np.stack([operands[side].cpu().numpy() for side in ("lhs", "rhs")]).astype(np.int32)
    # Compare the compiler's edge set in the original vertex numbering to the independent input.
    u, v = vertices[pairs]
    if (len(u) != np.count_nonzero(graph) // 2 or not graph[u, v].all()
            or len(np.unique(np.minimum(u, v) * np.int64(len(graph)) + np.maximum(u, v))) != len(u)):
        raise ValueError("Decomposed AllDifferent constraints changed the input coloring graph")
    return vertices, pairs, triangles


@dataclass
class NativeEdgeLayout:
    """Loss-relevant projection of a compiled coloring instance, in the compiler's row order."""
    var_count: int
    aug_merged_domain_size: int
    edges: dict
    n_bool_cols = 0
    builder_ops = ()
    merged_domain_min = aug_merged_domain_min = 1
    constraint_types = frozenset({"!="})

    @property
    def n_int_rows(self):
        return self.var_count


class CompiledColorings:
    def __init__(self, vertices, pairs, vertex_ptr, pair_ptr, colors):
        self.vertices = vertices
        self.pairs = pairs
        self.vertex_ptr = vertex_ptr
        self.pair_ptr = pair_ptr
        self.colors = colors

    def batch(self, indices, device):
        placements, instances = [], []
        for batch_index, index in enumerate(indices):
            lo, hi = self.pair_ptr[index:index + 2]
            if lo == hi:
                continue
            start, stop = self.vertex_ptr[index:index + 2]
            ids = self.vertices[start:stop]
            left, right = self.pairs[:, lo:hi]
            flags = torch.zeros(len(left), dtype=torch.bool)
            edges = {"!=": {(0, 0): dict(lhs=left, rhs=right, lneg=flags, rneg=flags)}}
            instances.append(NativeEdgeLayout(len(ids), self.colors, edges))
            placements.append((batch_index, ids))
        if not instances:
            return CompiledLoss([], 0)
        rows = torch.tensor([row for row, _ in placements], device=device)
        # Native packing ignores rows after var_count. The gather aligns isolated and permuted vertices.
        nodes = torch.nn.utils.rnn.pad_sequence([ids for _, ids in placements], batch_first=True).to(device)
        count = sum(len(ins.edges["!="][0, 0]["lhs"]) for ins in instances)
        return CompiledLoss(instances, count, (rows[:, None], nodes))

    @classmethod
    def from_graphs(cls, graphs, colors):
        records = [compile_coloring(graph, colors) for graph in graphs]
        vertices, pairs, _ = zip(*records)
        return cls(torch.from_numpy(np.concatenate(vertices)).long(),
                   torch.from_numpy(np.concatenate(pairs, axis=1)).long(),
                   np.cumsum([0, *map(len, vertices)]),
                   np.cumsum([0, *(pair.shape[1] for pair in pairs)]), colors)

    @classmethod
    def load(cls, path, colors, archive_hash, graphs):
        manifest = json.loads((path/"results.json").read_text())
        file = path/"compiled.npz"
        if (manifest["method"] != SOURCE_METHOD or manifest["colors"] != colors
                or manifest["archive_sha256"] != archive_hash or manifest["graphs"] != graphs
                or manifest["cache_sha256"] != digest(file)):
            raise ValueError("Compiled coloring archive provenance mismatch")
        with np.load(file, allow_pickle=False) as data:
            return cls(torch.from_numpy(data["vertices"]).long(), torch.from_numpy(data["pairs"]).long(),
                       data["vertex_ptr"], data["pair_ptr"], colors), manifest


class CompiledLoss:
    def __init__(self, instances, term_count, gather=None):
        self.instances = instances
        self.term_count = term_count
        self.gather = gather
        self.cache = {}

    def endpoints(self):
        """Compiled inequalities in the original vertex numbering for the RUN-CSP baseline."""
        rows, nodes = self.gather
        local = [instance.edges["!="][0, 0] for instance in self.instances]
        device = nodes.device
        graph_rows = torch.arange(len(local), device=device).repeat_interleave(
            torch.tensor([len(edge["lhs"]) for edge in local], device=device))
        left = torch.cat([edge["lhs"] for edge in local]).to(device)
        right = torch.cat([edge["rhs"] for edge in local]).to(device)
        return rows.flatten()[graph_rows], nodes[graph_rows, left], nodes[graph_rows, right]

    def __call__(self, probabilities, method):
        dim, log_loss = RELAXATIONS[method]
        if not self.instances:
            return probabilities.sum() * 0
        if self.gather is None:  # Shared Sudoku topology, one copy per board.
            inputs = probabilities.unsqueeze(0)
        else:  # Independent coloring model per graph, one copy per model.
            inputs = probabilities[self.gather].unsqueeze(1)
        packed = build_augmented_predictions_batched(inputs, self.instances, dim, use_nested_loss_dim=True, cache=self.cache)
        total = calculate_parallel_loss(packed, self.instances, dim, cache=self.cache, log_loss=log_loss)
        return total / (inputs.shape[1] * self.term_count)



def build_archive(graphs, colors, path, archive_hash, workers=1, progress=None):
    from concurrent.futures import ProcessPoolExecutor
    import itertools
    from contextlib import nullcontext

    # Share the native compiler's sparse output across epochs, loss arms and seeds.
    arrays, pairs = [], []
    vertex_ptr, pair_ptr = [0], [0]
    triangles = 0
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        mapper = pool.map if pool is not None else map
        args = (compile_coloring, graphs, itertools.repeat(colors))
        results = mapper(*args, chunksize=20) if pool is not None else mapper(*args)
        for vertices, endpoints, nt in results:
            arrays.append(vertices)
            pairs.append(endpoints)
            vertex_ptr.append(vertex_ptr[-1] + len(vertices))
            pair_ptr.append(pair_ptr[-1] + endpoints.shape[1])
            triangles += nt
            if progress and len(arrays) % 100 == 0:
                progress(len(arrays))
    file = path/"compiled.npz"
    tmp = path/"compiled.tmp.npz"
    np.savez(tmp, vertices=np.concatenate(arrays), pairs=np.concatenate(pairs, axis=1),
             vertex_ptr=np.array(vertex_ptr), pair_ptr=np.array(pair_ptr))
    tmp.replace(file)
    from expmon.reporter import atomic_json
    stats = dict(method=SOURCE_METHOD, graphs=len(graphs), colors=colors, edges=pair_ptr[-1],
                 triangle_globals=triangles, binary_globals=pair_ptr[-1] - 3*triangles,
                 archive_sha256=archive_hash, cache_sha256=digest(file))
    atomic_json(path/"results.json", stats)
    return stats



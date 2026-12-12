"""CPMpy decomposition shared by all six MaxCut training objectives."""
import torch
from cpmpy import AllDifferent, Model, intvar
from cpmpy.consformer.benchmark.validate import build_instance
from cpmpy.consformer.model.criterion import _primitive_violation

DIMS = {'godel': 0, 'lukasiewicz': 1, 'product': 2}


def compile_edges(number_vertices, edges):
    variables = intvar(1, 2, shape=number_vertices, name='side')
    vertex_id = {x.name: i for i, x in enumerate(variables)}
    constraints = Model([AllDifferent(variables[u], variables[v]) for u, v in edges])
    instance = build_instance('AllDifferent (decomposed)', constraints.constraints)
    assert set(instance.edges) == {'!='} and not instance.global_cons and not instance.builder_ops
    assert instance.aug_merged_domain_size == 2 and set(instance.edges['!=']) == {(0,0)}
    columns = instance.edges['!='][0,0]
    assert not columns['lneg'].any() and not columns['rneg'].any()
    names = torch.tensor([vertex_id[var.name] for var in instance.var_list], dtype=torch.int64)
    u, v = [names[columns[key].cpu().long()] for key in ('lhs','rhs')]
    # Store one inequality per undirected pair in the original vertex order.
    a, b = torch.minimum(u,v), torch.maximum(u,v)
    order = (a * number_vertices + b).argsort()
    result = torch.stack([a[order], b[order]])
    assert result.T.tolist() == [list(pair) for pair in sorted(edges)]
    return result


def loss(prediction, pairs, weights, method, nll):
    u,v = pairs
    violation = _primitive_violation('!=', prediction[:,u], prediction[:,v], DIMS[method], log_loss=nll)
    return (weights * violation).sum() / len(prediction)


def cut_values(sides, edges):
    u,v,w = edges
    return ((sides[:,u] != sides[:,v]) * w).sum(1)

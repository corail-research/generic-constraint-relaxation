import itertools
import operator
import torch
import torch.nn.functional as F


from ..instance import CPM_instance, BINARY_TYPES, BOOL_OPS, UNDECOMPOSED_GLOBALS

# Constraint types with a relaxation: the binary primitives, and the globals kept whole (see instance.py), whose dedicated
# losses are registered in GLOBAL_LOSSES (below calculate_sequential_loss).
SUPPORTED_CONSTRAINTS_LOSS = BINARY_TYPES | UNDECOMPOSED_GLOBALS
# Binary types computed by calculate_parallel_loss (edge lists). Emptying it makes calculate_sequential_loss compute them
# one at a time (sequential reference of the parallel loss, used by the tests).
PARALLELIZABLE_CONSTRAINTS_ADJ = set(BINARY_TYPES)

def get_constraint_accuracy(predictions, instance: CPM_instance):
    """
    computes the accuracy based on the evaluation of the constraints
    """
    constraints = instance.constraints
    # var_list = instance.var_list
    # var_inds = instance.var_inds
    batch_size = predictions.shape[0]
    constraint_count = len(constraints)
    acc = torch.tensor(0)

    for b in range(batch_size):
        # TODO: PROBLEM! this is only setting variables with var_ind set (makes sense),
        # but never actually resetting to base dataset / == constraints when we have them!
        # AND with subset threshold, not actually resetting the non-var_inds to their randomly assigned val!!
        # SOLUTION: would probably having a flag to set onehot without checking var_inds... 
        # but then would have to debug make sure that the predictions have the base constant values in it,
        # and are not overwritten by model's prediction! but I THINK it's good on that end 
        #                           (aka model.predict() is mb already applying mask and skipping raw input to output)
        # --> ignore var inds: check debug to make sure that fixes the problem!

        # TODO: hetdom idea #2, also need to filter these values for a valid constraint accuracy!
        # TBD, ex. if already merging into a pseudo-idea#1 at this point then mb nothing to change?
        instance.set_variables_onehot(predictions[b], ignore_var_inds=True)
    # acc is the # of correct constraints
        acc += sum([(1 if c.value() else 0) for c in constraints])

    # Constraint accuracy is normalized w.r.t. the number of constraints of the problem
    return (acc / constraint_count), batch_size


def get_label_accuracy(predictions, labels, masks):
    """
    if labels are available for the task, use this function to get the exact accuracy using the labels
    output has size (batch_size, seq_len, embed_size)
    """
    batch_size, _, _ = predictions.size()

    # HET-DOM proofing needed
    # i think ok for idea #1, but #2 would need the fameux pseudo-idea#1 merge,
    # to be back in mathematical semantics, and not meta-domain semantics
    max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
    predictions_one_hot = torch.zeros_like(predictions)
    predictions_one_hot.scatter_(-1, max_indices, 1)
    predictions = predictions_one_hot

    labels_batch_size, _, _ = labels.size()

    correct = predictions == labels
    acc_ex = torch.sum(torch.all(correct[masks], dim=-1))
    acc_ex_whole = torch.sum(torch.all(correct.view(batch_size, -1), dim=-1))

    return acc_ex, acc_ex_whole, labels_batch_size

def _negated_rows(x, lb):
    """Distribution of ~b for boolean rows: columns of the values 0 and 1 are swapped (other rows are never used negated)."""
    assert lb <= 0 and 1 - lb < x.shape[-1], "Boolean domain must include 0 and 1."
    perm = torch.arange(x.shape[-1], device=x.device)
    perm[-lb], perm[1 - lb] = 1 - lb, -lb
    return x[..., perm]


def _alldifferent_loss(x, loss_dim):
    """
    batch loss should take in tensor of size (n, seq_len, embed_size)
    and assume that each item in seq_len is all different
    """
    x_sum_seq = x.sum(dim=1)
    # SUM over the batch (copies/assignments), like every other constraint loss: the trainer normalizes the total by
    # (batch_size * augment_factor). (nn.MSELoss also averaged over the batch, which divided this loss a second time, by
    # the number of copies, so its value depended on how the copies were batched.)
    if x.shape[1] < x.shape[-1]:  # fewer arguments than values
        return _alldifferent_more_values_violation(x_sum_seq).sum()
    return _alldifferent_violation(x_sum_seq).sum()


def _alldifferent_violation(counts):
    """Violation (...,) of alldifferent with as many arguments as values, from counts (..., D), the expected number of
    arguments taking each value: each value should be taken exactly once (mean over the values)."""
    return ((counts - 1) ** 2).mean(dim=-1)


def _alldifferent_more_values_violation(counts):
    """Violation (...,) of alldifferent with fewer arguments than values, from counts (..., D): each value should be taken
    at most once, sum over the values of ReLU(c - 1) + c * |1 - c| (0 iff every count is 0 or 1)."""
    return (F.relu(counts - 1) + counts * (1 - counts).abs()).sum(dim=-1)


def _cardinality_loss(x, expanded_occurences, ignore_inds = None):
    """
    x of size (n, seq_len, embed_size)
    expanded_occurences of size (embed_size), with 0s
    """
    if ignore_inds is None:
        ignore_inds = torch.zeros_like(expanded_occurences).to(torch.bool)
        ignore_inds = ignore_inds.unsqueeze(0)

    targets = expanded_occurences.unsqueeze(0)
    x_sum_seq = x.sum(dim=1)
    return _cardinality_violation(x_sum_seq, targets, ignore_inds).sum()


def _cardinality_violation(counts, targets, ignore):
    """Violation (...,) of gcc from counts (..., D): distance to the targets (..., D), over the values not ignored."""
    return (torch.abs(targets - counts) * ~ignore).sum(dim=-1)

def get_inequality_loss_mask(name, embed_size, device=None):
    if device == None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if name == '<=':
        ineq_mask = torch.tril(torch.ones(embed_size, embed_size), diagonal=-1).to(device=device)
    elif name == '<':
        ineq_mask = torch.tril(torch.ones(embed_size, embed_size), diagonal=0).to(device=device)
    elif name == '>=':
        ineq_mask = torch.triu(torch.ones(embed_size, embed_size), diagonal=1).to(device=device)
    elif name == '>':
        ineq_mask = torch.triu(torch.ones(embed_size, embed_size), diagonal=0).to(device=device)
    else:
        raise ValueError(f"Unknown inequality: {name}")

    return ineq_mask


# t-norm of the loss_dim: 0 -> Goedel (min), 1 -> Lukasiewicz (relu(u + v - 1)), else product. Each one is also a copula.
def _tnorm(u, v, loss_dim):
    if loss_dim == 0:
        return torch.min(u, v)
    if loss_dim == 1:
        return torch.relu(u + v - 1)
    return u * v


# "use_nested_loss_dim" hyperparameter (boolean): how the operands of every synthetic variable (sub-expression, including the
# comparisons ==, !=, <, ... and the operators and, or, -> nested in an expression) are combined:
#   False (default): probabilistic view, weighted model counting, i.e. independent operands (product, like loss_dim 2),
#                    whatever the loss_dim;
#   True:            the t-norm of loss_dim, 0: comonotone (min), 1: countermonotone (Lukasiewicz), 2: independent (product).
#                    Gödel and Lukasiewicz then keep their usual behaviour: saturation (relu = 0) and gradients routed to one side of min.
# Top-level constraints (instance.constraints: ==, !=, <, ..., and, or, ->) always follow loss_dim, whatever use_nested_loss_dim:
# the hyperparameter only affects the builders of the synthetic variables, never the loss functions.

def _joint_ld(loss_dim, use_nested_loss_dim=False):
    """loss_dim used to couple two operands: loss_dim if use_nested_loss_dim, else 2 (product, weighted model counting)."""
    if not isinstance(use_nested_loss_dim, bool):
        raise TypeError(f"use_nested_loss_dim must be a boolean, got {use_nested_loss_dim!r}")
    return loss_dim if use_nested_loss_dim else 2


def _coupling_joint(a, b, ld):
    """
    Joint distribution J (..., D, D), J[u, v] = P(a = u, b = v), of two operands of marginals a, b (..., D): the copula
    of the t-norm of ld applied to their CDFs, i.e. comonotone (0), countermonotone (1) or independent (2) operands.
    """
    if ld == 2:
        return a.unsqueeze(-1) * b.unsqueeze(-2)
    cdf = F.pad(_tnorm(a.cumsum(-1).unsqueeze(-1), b.cumsum(-1).unsqueeze(-2), ld), (1, 0, 1, 0))
    return cdf[..., 1:, 1:] - cdf[..., :-1, 1:] - cdf[..., 1:, :-1] + cdf[..., :-1, :-1]


def _quantile_pairing(rows, flips):
    """
    Comonotone / countermonotone coupling of n operands, without materializing their joint (D^n cells, at most n * D of them
    are non-zero): with U ~ Uniform(0, 1), operand k takes the value Q_k(U), or Q_k(1 - U) if flips[k], Q_k being its quantile
    function. rows: n distributions (..., D_k) (leading dims broadcast); operand 0 must not be flipped.
    Returns lengths (..., S): probability of each segment of U, and idx: for each operand, its value index (..., S) on the segment.
    Same values (and gradients, through the lengths) as the H-volume of _coupling_joint: both are the same piecewise linear
    function of the CDFs. Memory O(n * D) per operand set, instead of D^2.
    """
    assert not flips[0]
    lead = torch.broadcast_shapes(*(r.shape[:-1] for r in rows))
    cdfs = [r.expand(*lead, r.shape[-1]).cumsum(-1) for r in rows]
    points = [1 - c if flip else c for c, flip in zip(cdfs, flips)]
    t = torch.cat([torch.zeros_like(cdfs[0][..., :1])] + points, -1).sort(-1).values
    lengths = t[..., 1:] - t[..., :-1]
    mid = ((t[..., 1:] + t[..., :-1]) / 2).detach()
    idx = [torch.searchsorted(c.detach().contiguous(), (1 - mid) if flip else mid, right=True) for c, flip in zip(cdfs, flips)]
    # A CDF whose total is slightly below 1 (rounding, ~1e-6 in float32) leaves a tail of U beyond its last value: like the
    # H-volume, this tail is not assigned (clamping it would put its mass on the last value of the domain, outside the support).
    beyond = torch.stack([i >= c.shape[-1] for i, c in zip(idx, cdfs)]).any(0)
    return lengths.masked_fill(beyond, 0), [i.clamp_(max=c.shape[-1] - 1) for i, c in zip(idx, cdfs)]


def _joint_mass(a, b, ld, pairs):
    """Joint mass (...,) of the value pairs (u, v) selected by pairs (D, D), for operands a, b (..., D) coupled following ld.
    The joint is never materialized: O(D) memory per pair of operands."""
    if ld == 2:
        return ((a @ pairs) * b).sum(-1)
    lengths, (i, j) = _quantile_pairing([a, b], [False, ld == 1])
    return (lengths * pairs.flatten()[i * pairs.shape[-1] + j]).sum(-1)


def _agreement(a, b, ld):
    """P(a == b) (...,) for unordered values: maximal (0), minimal (1) or independent (2) coupling of a, b (..., D)."""
    return _tnorm(a, b, ld).sum(-1)


def _bool_violation(op, p, q, ld):
    """P(p op q is false) for two literals given as probabilities of being true, coupled following ld (a -> b being ~a | b)."""
    if op == "and":
        return 1 - _tnorm(p, q, ld)
    if op == "or":
        return _tnorm(1 - p, 1 - q, ld)
    if op == "->":
        return _tnorm(p, 1 - q, ld)
    raise ValueError(f"Unknown operation: {op}")


_INT_OPS = {"sum": operator.add, "sub": operator.sub, "mul": operator.mul}  # integer operations of the builders (and "neg")


def _relation_mass(op, lhs, rhs, ld, holds, ineq_mask=None):
    """
    The single formula of every binary type op (BINARY_TYPES), per pair (...,): P(lhs op rhs holds) if holds (value of a boolean
    synthetic variable, see the builders), else P(lhs op rhs fails) (violation of a top-level constraint, see the losses).
    Operands are coupled following ld. and / or / ->: lhs, rhs are probabilities of being true, otherwise distributions over
    the augmented domain (last dim). ineq_mask: violating value pairs of an ordered comparison (get_inequality_loss_mask).
    """
    if op in ("==", "!="):
        agreement = _agreement(lhs, rhs, ld)
        return agreement if (op == "==") == holds else 1 - agreement
    if op in BOOL_OPS:
        violation = _bool_violation(op, lhs, rhs, ld)
        return 1 - violation if holds else violation
    if ineq_mask is None:
        ineq_mask = get_inequality_loss_mask(op, lhs.shape[-1], lhs.device).to(lhs.dtype)
    return _joint_mass(lhs, rhs, ld, 1 - ineq_mask if holds else ineq_mask)


def _primitive_violation(cons_type, lhs, rhs, loss_dim, ineq_mask=None, log_loss=False):
    """Violation of the top-level constraint (lhs cons_type rhs), per pair (A, E): the caller chooses the reduction.
    Every type follows loss_dim (whatever use_nested_loss_dim). log_loss (hyperparameter, see get_hyperparameters):
    -log P(holds) instead of 1 - P(holds)."""
    violation = _relation_mass(cons_type, lhs, rhs, loss_dim, holds=False, ineq_mask=ineq_mask)
    if log_loss:  # clamped: a sure violation costs -log(1e-6) ~ 13.8
        return -torch.log((1 - violation).clamp_min(1e-6))
    return violation


def _pairwise_constraint_loss(X, P, cons, instance: CPM_instance, loss_dim: int, log_loss=False):
    """
    Loss of a single binary constraint (lhs op rhs) of a type in PARALLELIZABLE_CONSTRAINTS_ADJ, over the A copies of X (A, n_int_rows, D)
    and P (A, n_bool_cols). Sequential reference of calculate_parallel_loss: operands are located one constraint at a time
    (in lhs/rhs order, with negations and constants), instead of edge lists.
    """
    lb = instance.aug_merged_domain_min
    operands = [instance.get_operand(arg) for arg in cons.args]
    assert len(operands) == 2, f"Binary constraint expected, got {cons}"
    fetch = _fetch_prob if cons.name in BOOL_OPS else _fetch_dist
    lhs, rhs = (fetch(X, P, o, lb) for o in operands)
    return _primitive_violation(cons.name, lhs, rhs, loss_dim, log_loss=log_loss).sum()


# Computes the generic loss of all non-parallelizable constraints, sequentially
def calculate_sequential_loss(predictions, instance: CPM_instance, loss_dim: int, bool_probs=None, log_loss=False):
    """
    predictions: X (A, n_int_rows, D) from build_augmented_predictions, bool_probs: its P (A, n_bool_cols)
    (only needed if a constraint of a type in PARALLELIZABLE_CONSTRAINTS_ADJ is computed here, see below).
    Constraints of a type in PARALLELIZABLE_CONSTRAINTS_ADJ are skipped, they are computed by calculate_parallel_loss.
    Emptying that set makes this function compute every constraint, one at a time (sequential reference of the parallel loss).
    Top-level constraints follow loss_dim (use_nested_loss_dim only affects the builders, see _joint_ld).
    log_loss: loss of the binary constraints, see _primitive_violation (the globals keep their dedicated losses).
    """
    batch_size = predictions.shape[0]
    loss = torch.zeros((), device=predictions.device, dtype=predictions.dtype)
    if bool_probs is None:
        bool_probs = torch.zeros(batch_size, instance.n_bool_cols, device=predictions.device, dtype=predictions.dtype)
    if not BINARY_TYPES <= PARALLELIZABLE_CONSTRAINTS_ADJ:  # never in production: no python loop over the binary constraints
        for cons in instance.constraints:
            if cons.name in BINARY_TYPES and cons.name not in PARALLELIZABLE_CONSTRAINTS_ADJ:
                loss += _pairwise_constraint_loss(predictions, bool_probs, cons, instance, loss_dim, log_loss)
    for name, g in instance.global_cons.items():
        loss += GLOBAL_LOSSES[name](predictions, g, loss_dim).sum()
    return loss


def _global_counts(X, g):
    """
    (A, G, D) expected number of arguments taking each value, for each of the G constraints of a global type
    (g: instance.global_cons[type], see CPM_instance._add_global): their constants, plus the sum of their rows of X.
    One gather and one index_add for all of them (instead of one call per constraint).
    """
    if g["rows"].device != X.device:  # first call on this device: move the precomputed tensors once, then reuse them
        with torch.inference_mode(False):  # regular tensors, even if first moved during inference (solver's model_predict)
            g.update({k: t.to(X.device) for k, t in g.items() if torch.is_tensor(t)})
    return g["const_counts"].to(X.dtype).expand(X.shape[0], -1, -1).index_add(1, g["gid"], X[:, g["rows"]])


def _alldifferent_constraint_loss(X, g, loss_dim: int):
    """
    Each constraint with as many arguments as values D gets _alldifferent_violation, each one with fewer gets
    _alldifferent_more_values_violation, each formula computed only on its constraints. D is only known here (a batch can
    widen it): the split of the constraints is computed on the cpu from g["n_args"], once per D and device (cached in g).
    """
    counts = _global_counts(X, g)
    D = counts.shape[-1]
    key = (D, counts.device)
    split = g.setdefault("more_values_split", {})
    if key not in split:
        more = [n < D for n in g["n_args"]]
        if all(more) or not any(more):
            split[key] = all(more)
        else:
            split[key] = (torch.tensor([i for i, m in enumerate(more) if m], device=counts.device),
                          torch.tensor([i for i, m in enumerate(more) if not m], device=counts.device))
    s = split[key]
    if s is True:
        return _alldifferent_more_values_violation(counts)
    if s is False:
        return _alldifferent_violation(counts)
    i_more, i_eq = s
    out = counts.new_empty(counts.shape[:-1])
    out[:, i_more] = _alldifferent_more_values_violation(counts[:, i_more])
    out[:, i_eq] = _alldifferent_violation(counts[:, i_eq])
    return out


def _gcc_constraint_loss(X, g, loss_dim: int):
    return _cardinality_violation(_global_counts(X, g), g["targets"], g["ignore"])


# Dedicated loss of every global constraint kept whole (instance.UNDECOMPOSED_GLOBALS): fn(X, g, loss_dim) -> (A, G), the
# violation of each of the G constraints of g (the caller chooses the reduction), g the group of all the constraints of that
# type: instance.global_cons[type] (precomputed rows and constants, see CPM_instance._add_global), or _concat_globals
GLOBAL_LOSSES = {"alldifferent": _alldifferent_constraint_loss, "gcc": _gcc_constraint_loss}
assert set(GLOBAL_LOSSES) >= UNDECOMPOSED_GLOBALS, \
    f"Global constraints kept whole without a dedicated loss: {sorted(UNDECOMPOSED_GLOBALS - set(GLOBAL_LOSSES))}"

def _concat_edges(instances, cons_type, key, int_offsets, bool_offsets):
    """
    Concatenates the edges (cons_type, key) of all instances, turning their stored indices into positions for _edge_operand:
    local row/column + offset of the instance's block in the concatenated tensors, constant value - lb (its column, done
    here on the cpu, where the offsets are added anyway, rather than on the device).
    Returns cpu tensors lhs, rhs, lneg, rneg, and inst: the index (in instances) of the instance of every edge.
    """
    lkind, rkind = key
    offsets = (int_offsets, bool_offsets, [-instances[0].aug_merged_domain_min] * len(instances))  # indexed by operand kind
    lhs, rhs, lneg, rneg, inst = [], [], [], [], []
    for i, instance in enumerate(instances):
        edges = instance.edges.get(cons_type, {}).get(key)
        if edges is None:
            continue
        lhs.append(edges["lhs"] + offsets[lkind][i])
        rhs.append(edges["rhs"] + offsets[rkind][i])
        lneg.append(edges["lneg"])
        rneg.append(edges["rneg"])
        inst.append(torch.full((len(edges["lhs"]),), i))
    return torch.cat(lhs), torch.cat(rhs), torch.cat(lneg), torch.cat(rneg), torch.cat(inst)


def _batch_edges(instances, device):
    """
    Edges of all instances on the device, per constraint type and operand kinds (see _concat_edges):
    {cons_type: {key: (lhs, rhs, lneg, rneg, has_lneg, has_rneg, inst)}}, has_*neg: python bools, whether any operand is negated.
    """
    int_offsets, bool_offsets, _, _ = augmented_offsets(instances)
    edges = {}
    for cons_type in (extract_constraint_names(instances) & PARALLELIZABLE_CONSTRAINTS_ADJ):
        for key in set().union(*[instance.edges.get(cons_type, {}).keys() for instance in instances]):
            lhs, rhs, lneg, rneg, inst = _concat_edges(instances, cons_type, key, int_offsets, bool_offsets)
            has_lneg, has_rneg = bool(lneg.any()), bool(rneg.any())  # checked on cpu, before sending to the device
            edges.setdefault(cons_type, {})[key] = (lhs.to(device), rhs.to(device), lneg.to(device), rneg.to(device),
                                                    has_lneg, has_rneg, inst.to(device))
    return edges


def _concat_globals(instances, device):
    """
    Groups of global constraints of all instances (CPM_instance.global_cons) on the device, concatenated per type into one
    group (same keys, rows shifted to the concatenated X), plus "inst": (G,) the index (in instances) of each constraint's instance.
    """
    int_offsets = augmented_offsets(instances)[0]
    parts = {}
    for i, instance in enumerate(instances):
        for name, g in instance.global_cons.items():
            parts.setdefault(name, []).append((i, g))
    groups = {}
    for name, gs in parts.items():
        sizes = [len(g["const_counts"]) for _, g in gs]
        starts = [0, *itertools.accumulate(sizes[:-1])]  # index of each instance's first constraint in the group
        cat = lambda key: None if gs[0][1][key] is None else torch.cat([g[key].to(device) for _, g in gs])
        groups[name] = {"rows": torch.cat([g["rows"].to(device) + int_offsets[i] for i, g in gs]),
                        "gid": torch.cat([g["gid"].to(device) + s for (_, g), s in zip(gs, starts)]),
                        "const_counts": cat("const_counts"), "n_args": [n for _, g in gs for n in g["n_args"]],
                        "targets": cat("targets"), "ignore": cat("ignore"),
                        "inst": torch.cat([torch.full((n,), i, device=device) for (i, _), n in zip(gs, sizes)])}
    return groups


def _cached(cache, name, build):
    """build() once for a fixed batch (list of instances, device) whose caller keeps the dict cache, else at every call (None).
    For the index tensors of a batch, which do not depend on the predictions (solving: same batch at every iteration)."""
    if cache is None:
        return build()
    if name not in cache:
        cache[name] = build()
    return cache[name]


def _edge_operand(X, P, kind, idx, neg, has_neg, lb):
    """
    Distribution over the augmented domain of one operand of every edge: (A, E, D), or (1, E, D) for constants.
    X (A, n_int_rows, D), P (A, n_bool_cols), idx / neg (E,), has_neg: python bool, whether any of neg is set.
    idx holds positions: rows of X (kind 0), columns of P (kind 1), or for constants (kind 2) their columns of the augmented domain,
    i.e. stored value - lb (see _concat_edges), already checked to be in the domain (CPM_instance._check_onehot_constant).
    """
    D = X.shape[-1]
    if kind == 0:
        d = X[:, idx]
        if has_neg:
            d = torch.where(neg.view(1, -1, 1), _negated_rows(d, lb), d)
        return d
    if kind == 1:
        p = P[:, idx]
        if has_neg:
            p = torch.where(neg.view(1, -1), 1 - p, p)
        return _bool_to_dist(p, lb, D)
    return F.one_hot(idx, D).to(X.dtype).unsqueeze(0)


def _edge_literal(X, P, kind, idx, neg, has_neg, lb):
    """P(literal is true) of one operand of every edge: (A, E), or (1, E) for constants (kind 2: idx holds their values)."""
    p = X[:, idx, 1 - lb] if kind == 0 else P[:, idx] if kind == 1 else idx.to(X.dtype).unsqueeze(0)
    if has_neg:
        p = torch.where(neg.view(1, -1), 1 - p, p)
    return p


def augmented_offsets(instances):
    """Position of each instance's block in the concatenated tensors: (int_offsets, bool_offsets, n_int_rows, n_bool_cols)."""
    int_offsets, bool_offsets = [], []
    n_int = n_bool = 0
    for instance in instances:
        int_offsets.append(n_int)
        bool_offsets.append(n_bool)
        n_int += instance.n_int_rows
        n_bool += instance.n_bool_cols
    return int_offsets, bool_offsets, n_int, n_bool


def split_augmented_predictions(aug_preds, instances):
    """Concatenated (X, P) of build_augmented_predictions_batched -> one (X, P) per instance (views, no copy)."""
    X, P = aug_preds
    int_offsets, bool_offsets, _, _ = augmented_offsets(instances)
    return [(X[:, i0:i0 + inst.n_int_rows], P[:, b0:b0 + inst.n_bool_cols])
            for inst, i0, b0 in zip(instances, int_offsets, bool_offsets)]


def calculate_parallel_loss(aug_preds, instances: list[CPM_instance], loss_dim: int, per_instance=False, cache=None, log_loss=False):
    """
    Returns the total loss (scalar), or if per_instance the loss of every copy of every instance, (A, len(instances)).
    cache: optional dict kept by the caller for a fixed batch, where the edges are built once (see _cached).
    aug_preds: either the concatenated (X, P) of all instances, as returned by build_augmented_predictions_batched,
    or one (X, P) per instance, as returned by build_augmented_predictions (concatenated here), with the same number A of copies.
    Instances can have different sizes: their blocks are concatenated along the row axis (no padding), and every constraint
    of a parallelizable type is an edge between two rows (see CPM_instance.edges), whose loss is computed in one go over
    all edges of all instances and all copies. Memory is O(A * n_edges * D), instead of O(A * n_rows^2 * D)
    (the joints of the ordered comparisons are never materialized, see _joint_mass).
    Top-level constraints follow loss_dim (use_nested_loss_dim only affects the builders, see _joint_ld).
    log_loss: loss of each constraint, see _primitive_violation.
    """
    if torch.is_tensor(aug_preds[0]):
        X, P = aug_preds
    else:
        assert len(aug_preds) == len(instances), f"{len(aug_preds)} prediction batches for {len(instances)} instances"
        X = aug_preds[0][0] if len(aug_preds) == 1 else torch.cat([x for x, _ in aug_preds], dim=1)
        P = aug_preds[0][1] if len(aug_preds) == 1 else torch.cat([p for _, p in aug_preds], dim=1)
    device = X.device
    lb = instances[0].aug_merged_domain_min
    emb_dim = X.shape[-1]

    _, _, n_int, n_bool = augmented_offsets(instances)
    assert X.shape[1] == n_int and P.shape[1] == n_bool, "Augmented predictions do not match the instances' layout"

    loss = torch.zeros((X.shape[0], len(instances)) if per_instance else (), device=device, dtype=X.dtype)
    for cons_type, groups in _cached(cache, "edges", lambda: _batch_edges(instances, device)).items():
        ineq_mask = get_inequality_loss_mask(cons_type, emb_dim, device).to(X.dtype) if cons_type in ('<=', '<', '>', '>=') else None
        fetch = _edge_literal if cons_type in BOOL_OPS else _edge_operand
        for key, (lhs, rhs, lneg, rneg, has_lneg, has_rneg, inst) in groups.items():
            x_l = fetch(X, P, key[0], lhs, lneg, has_lneg, lb)
            x_r = fetch(X, P, key[1], rhs, rneg, has_rneg, lb)
            violation = _primitive_violation(cons_type, x_l, x_r, loss_dim, ineq_mask, log_loss)  # (A, E)
            if per_instance:
                loss.index_add_(1, inst, violation)
            else:
                loss += violation.sum()

    return loss

def build_augmented_predictions(predictions, instance: CPM_instance, loss_dim: int = 2, use_nested_loss_dim=False):
    """
    Computes every synthetic variable of instance.aux_vars_dag, level by level, in the instance's packed layout.
    predictions: (A, max_var_count, merged_domain_size), one probability vector per base variable, for A copies of the instance.
    The operands of every synthetic variable are coupled following loss_dim if use_nested_loss_dim,
    else independent (product, weighted model counting), see _joint_ld and _coupling_joint.
    Returns (X, P):
        X: (A, instance.n_int_rows, D): one row per base variable, then one per non-boolean synthetic variable
           (row of a variable: instance.int_row[var]), each a distribution over the augmented domain:
           value v sits in column v - aug_merged_domain_min, D = aug_merged_domain_size >= merged_domain_size
        P: (A, instance.n_bool_cols): P(var == 1) of every boolean synthetic variable (column: instance.bool_col[var])
    The padding rows of `predictions` (max_var_count > var_count) are dropped, and there are no constant rows:
    constants are one-hot rows built on the fly. Hence, instances of different sizes are not padded to a common size,
    calculate_parallel_loss takes the list of their (X, P).
    """
    batch_size, _, emb = predictions.shape
    merged_lb = instance.merged_domain_min
    aug_lb, aug_size = instance.aug_merged_domain_min, instance.aug_merged_domain_size
    left_pad = merged_lb - aug_lb
    base = F.pad(predictions[:, :instance.var_count], (left_pad, aug_size - left_pad - emb))
    X = torch.cat([base, torch.zeros(batch_size, instance.n_int_rows - instance.var_count, aug_size,
                                     device=predictions.device, dtype=predictions.dtype)], dim=1)
    P = torch.zeros(batch_size, instance.n_bool_cols, device=predictions.device, dtype=predictions.dtype)
    ld = _joint_ld(loss_dim, use_nested_loss_dim)

    for level in instance.aux_vars_dag:
        # TODO: this could be parallelized, per level
        for var, expr in level:
            out = _build_primitive(X, P, expr, instance, ld)
            if var in instance.bool_col:
                if out.dim() != 1:
                    raise Exception(f"Boolean synthetic variable {var} is defined by a non-boolean expression: {expr}")
                P[:, instance.bool_col[var]] = out
            else:
                if out.dim() != 2:
                    raise Exception(f"Non-boolean synthetic variable {var} is defined by a boolean expression: {expr}")
                X[:, instance.int_row[var]] = out

    return X, P


def _fetch_dist(X, P, operand, lb):
    """(A, D) distribution of one operand (kind, idx, negated) as located by instance.get_operand:
    _edge_operand for a single operand. Always a copy (advanced indexing): X and P are later modified in place."""
    kind, idx, neg = operand
    one = torch.tensor([idx - lb if kind == 2 else idx], device=X.device)
    return _edge_operand(X, P, kind, one, torch.tensor([bool(neg)], device=X.device), bool(neg), lb)[:, 0].expand(X.shape[0], -1)


def _fetch_prob(X, P, operand, lb):
    """(A,) probability that one operand (kind, idx, negated) is true (a constant, kind 2, is its value): _edge_literal for a
    single operand. Always a copy (advanced indexing): X and P are later modified in place."""
    kind, idx, neg = operand
    one = torch.tensor([idx], device=X.device)
    return _edge_literal(X, P, kind, one, torch.tensor([bool(neg)], device=X.device), bool(neg), lb)[:, 0].expand(X.shape[0])


def _bool_to_dist(p, lb, D):
    """(..., ) probabilities of being true -> (..., D) distributions over the augmented domain, with lb the value of column 0."""
    onehot = F.one_hot(torch.tensor([-lb, 1 - lb], device=p.device), D).to(p.dtype)  # rows: value 0, value 1
    return (1 - p).unsqueeze(-1) * onehot[0] + p.unsqueeze(-1) * onehot[1]


def _build_primitive(X: torch.Tensor, P: torch.Tensor, expr, instance: CPM_instance, ld: int = 2):
    """
    Distribution (A, D) of an integer expression, or probability (A,) of a boolean expression, of which the arguments
    are base/synthetic variables (or constants) located in X and P. ld: loss_dim of the coupling of the operands (see _joint_ld).
    """
    lb = instance.aug_merged_domain_min
    op, operands = instance._builder_op(expr)  # same parsing as the batched builder (unsupported expressions raise there)
    if op in BOOL_OPS:
        return _relation_mass(op, _fetch_prob(X, P, operands[0], lb), _fetch_prob(X, P, operands[1], lb), ld, holds=True)
    dists = [_fetch_dist(X, P, o, lb) for o in operands]
    if op == "neg":
        return _neg(dists[0], lb)
    if op in BINARY_TYPES:  # comparisons: only the probability of being true is kept
        return _relation_mass(op, dists[0], dists[1], ld, holds=True)
    if op == "element":
        return _element(dists[:-1], dists[-1], lb)
    # integer operations, with dense joints (reference of the compact couplings of the batched builder); n-ary sum: left fold
    values = torch.arange(X.shape[-1], device=X.device) + lb
    out_values = _INT_OPS[op](values[:, None], values[None, :])
    total = dists[0]
    for d in dists[1:]:
        total = _push_forward(total, d, out_values, lb, ld)
    return total


def _push_forward(lhs, rhs, out_values, lb, ld):
    """
    Distribution (..., D) of f(lhs, rhs): the joint mass of every pair of values (u, v) goes to out_values[u, v] = f(u, v).
    Materializes the dense joint (..., D, D): used by the per-instance builder (reference) and for the product of two variables.
    """
    lhs, rhs = torch.broadcast_tensors(lhs, rhs)
    joint = _coupling_joint(lhs, rhs, ld).flatten(-2)
    cols = (out_values - lb).flatten()
    inside = (cols >= 0) & (cols < lhs.shape[-1])
    assert torch.all(joint[..., ~inside].abs() < 1e-6), "The augmented domain would discard non-zero probability mass!"
    return torch.zeros_like(lhs).scatter_add_(-1, cols[inside].expand(*lhs.shape[:-1], -1), joint[..., inside])


def _neg(x, lb):
    """Distribution (..., D) of -x."""
    cols = -2 * lb - torch.arange(x.shape[-1], device=x.device)
    inside = (cols >= 0) & (cols < x.shape[-1])
    assert torch.all(x[..., ~inside].abs() < 1e-6), "Negation would discard non-zero probability mass!"
    return torch.zeros_like(x).scatter_add_(-1, cols[inside].expand(*x.shape[:-1], -1), x[..., inside])


def _element(items, index, lb):
    """Distribution (..., D) of items[index]: mixture of the items' distributions, item k weighted by P(index == k).
    The same for every loss_dim: coupling the index with the items would make the result depend on the order of the array."""
    D = index.shape[-1]
    inside = [k for k in range(len(items)) if 0 <= k - lb < D]
    dropped = torch.ones(D, dtype=torch.bool, device=index.device)
    dropped[[k - lb for k in inside]] = False
    assert torch.all((index * dropped).abs() < 1e-6), "Element: the index has probability mass outside of the array!"
    return sum(index[..., k - lb, None] * items[k] for k in inside)


# ------------------------------------------------------------------------------------------------------------------------
# Batched builder: the synthetic variables of a batch of (possibly different) instances, computed level by level, with one
# group of tensor operations per (level, operation, operand kinds), whatever the number of instances. No dense joint (D x D)
# is materialized, except for the product of two variables: every operation below is O(D) (or O(D log D)) per node.

def _window(full, start, D):
    """
    out[..., e, c] = full[..., e, c + start[e]] (0 outside of full), for full (..., E, L) and start (E,): moves a distribution
    over an extended range of values to the D columns of the augmented domain. Asserts that no probability mass is dropped.
    """
    L = full.shape[-1]
    cols = start.view(-1, 1) + torch.arange(D, device=full.device)
    valid = (cols >= 0) & (cols < L)
    k = torch.arange(L, device=full.device)
    dropped = (k < start.view(-1, 1)) | (k >= start.view(-1, 1) + D)  # (E, L): entries of full outside of the window
    assert torch.all((full * dropped).abs() < 1e-6), "The augmented domain would discard non-zero probability mass!"
    return full.gather(-1, cols.clamp(0, L - 1).expand(*full.shape[:-1], D)) * valid


def _map_row(row, cols):
    """Distribution of f(x) for x ~ row (..., D): the mass of column c goes to column cols[..., c] (an operand is a constant)."""
    D = row.shape[-1]
    inside = (cols >= 0) & (cols < D)
    assert torch.all((row * ~inside).abs() < 1e-6), "The augmented domain would discard non-zero probability mass!"
    return torch.zeros_like(row).scatter_add_(-1, cols.clamp(0, D - 1).expand_as(row), row * inside)


def _conv_sum(rows):
    """
    Distribution (..., sum(L_k - 1) + 1) of the sum of independent operands (..., L_k), index 0 being the sum of their index 0:
    their convolution, computed directly (shift and add over the values of each operand). Same arithmetic as the outer product
    (exact zeros, unlike an FFT whose noise of +-1e-17 changes the ties of min / relu downstream), O(L) memory per node.
    """
    full = rows[0]
    for r in rows[1:]:
        out = full.new_zeros(*torch.broadcast_shapes(full.shape[:-1], r.shape[:-1]), full.shape[-1] + r.shape[-1] - 1)
        for u in range(r.shape[-1]):
            out[..., u:u + full.shape[-1]] += r[..., u:u + 1] * full
        full = out
    return full


def _sum_of_rows(rows, bases, constant, lb, ld, D, dtype):
    """
    Distribution (..., E, D) over the augmented domain of sum(rows) + constant, the rows (..., E, L_k) being coupled following ld
    (n-ary: left fold, like the per-instance builder), index 0 of row k having value bases[k], and constant (E,) a long tensor.
    Product: convolution; comonotone: one quantile pairing of all the rows (equal to the left fold); countermonotone:
    left fold of pairings (it depends on the order). Constants are a shift: the coupling with a point mass is unique.
    """
    if not rows:
        full, bases = torch.ones(1, constant.shape[0], 1, dtype=dtype, device=constant.device), [0]
    elif len(rows) == 1:
        full = rows[0]
    elif ld == 2:
        full = _conv_sum(rows)
    elif ld == 0:
        lengths, idx = _quantile_pairing(rows, [False] * len(rows))
        full = lengths.new_zeros(*lengths.shape[:-1], sum(r.shape[-1] - 1 for r in rows) + 1).scatter_add_(-1, sum(idx), lengths)
    else:
        full = rows[0]
        for r in rows[1:]:
            lengths, (i, j) = _quantile_pairing([full, r], [False, True])
            full = lengths.new_zeros(*lengths.shape[:-1], full.shape[-1] + r.shape[-1] - 1).scatter_add_(-1, i + j, lengths)
    return _window(full, lb - sum(bases) - constant, D)


def _pairing_pushforward(lhs, rhs, f, lb, ld):
    """Distribution (..., D) of f(lhs, rhs), lhs and rhs (..., D) being comonotone (ld 0) or countermonotone (ld 1)."""
    D = lhs.shape[-1]
    lengths, (i, j) = _quantile_pairing([lhs, rhs], [False, ld == 1])
    cols = f(i + lb, j + lb) - lb
    inside = (cols >= 0) & (cols < D)
    assert torch.all((lengths * ~inside).abs() < 1e-6), "The augmented domain would discard non-zero probability mass!"
    return lengths.new_zeros(*lengths.shape[:-1], D).scatter_add_(-1, cols.clamp(0, D - 1), lengths * inside)




def _builder_group(X, P, op, kinds, idx, neg, lb, ld):
    """
    Values of the E synthetic variables of one group of CPM_instance.builder_ops (concatenated over instances): (A|1, E, D)
    distributions for integer operations, (A|1, E) probabilities of being true for boolean ones.
    idx, neg: (E, n) cpu tensors, operand k being a row of X (kind 0), a column of P (kind 1), or the constant idx (kind 2).
    """
    device, D = X.device, X.shape[-1]
    has_neg = neg.any(0).tolist()  # checked on cpu, before sending to the device
    idx_d, neg_d = idx.to(device), neg.to(device)

    def dist(k):  # a constant's position is its column, value - lb (its value is kept in idx_d for the arithmetic below)
        return _edge_operand(X, P, kinds[k], idx_d[:, k] - lb if kinds[k] == 2 else idx_d[:, k], neg_d[:, k], has_neg[k], lb)

    def literal(k):
        return _edge_literal(X, P, kinds[k], idx_d[:, k], neg_d[:, k], has_neg[k], lb)

    if op in BOOL_OPS:
        return _relation_mass(op, literal(0), literal(1), ld, holds=True)
    if op == "neg":
        return _neg(dist(0), lb)
    if op in BINARY_TYPES:  # comparisons
        return _relation_mass(op, dist(0), dist(1), ld, holds=True)
    if op == "element":
        return _element([dist(k) for k in range(len(kinds) - 1)], dist(len(kinds) - 1), lb)

    constants = [k for k, kind in enumerate(kinds) if kind == 2]
    if op == "sum":
        # A boolean synthetic operand is the 2-value row [P(0), P(1)] (base value 0), not a row over the whole augmented
        # domain: same result, but the sum then grows by one value per boolean instead of D - 1 (n booleans: n + 1 values)
        def row(k):
            if kinds[k] != 1:
                return dist(k)
            p = literal(k)
            return torch.stack([1 - p, p], -1)
        operands = [k for k, kind in enumerate(kinds) if kind != 2]
        constant = idx[:, constants].sum(1) if constants else torch.zeros(idx.shape[0], dtype=torch.long)
        return _sum_of_rows([row(k) for k in operands], [0 if kinds[k] == 1 else lb for k in operands], constant.to(device),
                            lb, ld, D, X.dtype)

    f = _INT_OPS[op]
    values = torch.arange(D, device=device) + lb
    if constants:  # the coupling with a point mass is unique: the other operand's mass is moved to f(value, constant)
        if kinds[1] == 2:
            return _map_row(dist(0), f(values.view(1, -1), idx_d[:, 1].view(-1, 1)) - lb)
        return _map_row(dist(1), f(idx_d[:, 0].view(-1, 1), values.view(1, -1)) - lb)
    lhs, rhs = dist(0), dist(1)
    if ld != 2:
        return _pairing_pushforward(lhs, rhs, f, lb, ld)
    if op == "sub":  # lhs + (-rhs): the reversed row of rhs has its index 0 at value -(lb + D - 1)
        return _sum_of_rows([lhs, rhs.flip(-1)], [lb, -(lb + D - 1)], torch.zeros(idx.shape[0], dtype=torch.long, device=device),
                            lb, 2, D, X.dtype)
    return _push_forward(lhs, rhs, values[:, None] * values[None, :], lb, 2)  # product of two variables: dense joint


def _concat_builder_ops(instances, level, key, int_offsets, bool_offsets):
    """Concatenates the group `key` of `level` of every instance's builder_ops, shifting the rows / columns by the instances' offsets."""
    op, kinds = key
    idx, neg, out = [], [], []
    for i, instance in enumerate(instances):
        if level >= len(instance.builder_ops) or key not in instance.builder_ops[level]:
            continue
        group = instance.builder_ops[level][key]
        idx.append(group["idx"] + torch.tensor([[(int_offsets[i], bool_offsets[i], 0)[k] for k in kinds]]))
        neg.append(group["neg"])
        out.append(group["out"] + (bool_offsets[i] if op in BINARY_TYPES else int_offsets[i]))
    return torch.cat(idx), torch.cat(neg), torch.cat(out)


def _batch_builder_ops(instances, int_offsets, bool_offsets, device):
    """
    Index tensors of the batched builder, built once per batch: the base variables' gather (src_b, src_r: instance and row
    in predictions, dst: row in the concatenated X, on the device), and the groups of builder_ops of all instances, one dict
    {key: (idx, neg, out)} per level (see _concat_builder_ops).
    """
    src_b = torch.cat([torch.full((inst.var_count,), i, dtype=torch.long) for i, inst in enumerate(instances)])
    src_r = torch.cat([torch.arange(inst.var_count) for inst in instances])
    dst = src_r + torch.tensor(int_offsets, dtype=torch.long)[src_b]
    levels = []
    for level in range(max(len(inst.builder_ops) for inst in instances)):
        keys = set().union(*[inst.builder_ops[level].keys() for inst in instances if level < len(inst.builder_ops)])
        levels.append({key: _concat_builder_ops(instances, level, key, int_offsets, bool_offsets) for key in keys})
    return src_b.to(device), src_r.to(device), dst.to(device), levels


def build_augmented_predictions_batched(predictions, instances: list[CPM_instance], loss_dim: int = 2, use_nested_loss_dim=False,
                                        cache=None):
    """
    Synthetic variables of a batch of instances (possibly all different), computed in one go: same values as
    build_augmented_predictions on each instance, but with one group of tensor operations per (level, operation, operand kinds)
    for the whole batch, and without materializing the dense joints (O(D) memory per node instead of O(D^2)).
    predictions: (B, A, max_var_count, merged_domain_size), or a list of B (A, max_var_count, merged_domain_size), one per instance.
    Returns the concatenated (X, P): X (A, sum of n_int_rows, D), P (A, sum of n_bool_cols), the block of instance i starting at
    augmented_offsets(instances)[0][i] / [1][i] (see split_augmented_predictions). Accepted as is by calculate_parallel_loss.
    cache: optional dict kept by the caller for a fixed batch, where the index tensors are built once (see _cached).
    """
    ld = _joint_ld(loss_dim, use_nested_loss_dim)
    first = instances[0]
    lb, D, merged_lb = first.aug_merged_domain_min, first.aug_merged_domain_size, first.merged_domain_min
    assert all((i.aug_merged_domain_min, i.aug_merged_domain_size, i.merged_domain_min) == (lb, D, merged_lb) for i in instances), \
        "Instances of a batch must share their (augmented) merged domains"
    if not torch.is_tensor(predictions):
        predictions = torch.stack(list(predictions))
    B, A, _, emb = predictions.shape
    assert B == len(instances), f"{B} prediction batches for {len(instances)} instances"
    device = predictions.device
    int_offsets, bool_offsets, n_int, n_bool = augmented_offsets(instances)
    src_b, src_r, dst, levels = _cached(cache, "builder_ops", lambda: _batch_builder_ops(instances, int_offsets, bool_offsets, device))

    # base variables: one gather of the first var_count rows of every instance, written at the instance's offset
    left_pad = merged_lb - lb
    base = predictions.transpose(0, 1)[:, src_b, src_r]  # (A, n_base, emb)
    X = predictions.new_zeros(A, n_int, D)
    X[:, dst] = F.pad(base, (left_pad, D - left_pad - emb))
    P = predictions.new_zeros(A, n_bool)

    for groups in levels:
        for (op, kinds), (idx, neg, out) in groups.items():
            values = _builder_group(X, P, op, kinds, idx, neg, lb, ld)
            # in place, like the per-instance builder: the operands were gathered as copies, X / P values are not saved for backward
            if op in BINARY_TYPES:
                P[:, out.to(device)] = values.expand(A, -1)
            else:
                X[:, out.to(device)] = values.expand(A, -1, -1)
    return X, P


# On one-hot inputs, a satisfied constraint has a violation of exactly 0 (up to float noise), a violated one of at least
# 2 / D (alldifferent with D arguments: mean over the D values of (count - 1)^2), 3 for an alldifferent with fewer arguments
# (a value taken twice: ReLU(2 - 1) + 2 * |1 - 2|), 1 for a binary constraint, 1 for gcc.
SOLVED_VIOLATION_TOL = 1e-4


def solved_instances(hard_preds, instances: list[CPM_instance], cache=None):
    """
    Whether each instance's assignment is a solution: (len(instances),) bool, for hard_preds (len(instances), max_var_count,
    merged_domain_size) one-hot, one assignment per instance. Computed from the losses (loss_dim 2: on one-hot inputs every
    loss_dim gives 0 iff the constraint holds), per instance instead of summed: every constraint of every instance is checked
    in parallel, the globals of all instances included (one gather per type). cache: dict kept by the caller for a fixed batch
    (see _cached). Experimental: the constraints of LIMITATIONS.md whose loss is positive on valid solutions give False on
    those solutions, see loss_check_misses_solutions.
    """
    X, P = build_augmented_predictions_batched(hard_preds.unsqueeze(1), instances, loss_dim=2, cache=cache)
    violations = calculate_parallel_loss((X, P), instances, 2, per_instance=True, cache=cache)[0]
    for name, g in _cached(cache, "globals", lambda: _concat_globals(instances, X.device)).items():
        violations.index_add_(0, g["inst"], GLOBAL_LOSSES[name](X, g, 2)[0])
    return violations < SOLVED_VIOLATION_TOL


def loss_check_misses_solutions(instance: CPM_instance):
    """
    Whether the loss of a solution of instance can be positive (LIMITATIONS.md), i.e. solved_instances can miss its solutions:
    a clause of 3+ literals.
    """
    return any(c.name == "or" and len(c.args) > 2 for c in instance.constraints)


def extract_constraint_names(instances: list[CPM_instance]):
    # TODO: eventually if needed, can use this logic for model compatibility / supported problem -checks
    # TODO: mb centralize this logic of getting all types, so not recomputed each iter
    types_list = [instance.constraint_types for instance in instances]
    return set().union(*types_list)

def compute_quad_regularizer_penalty(predictions, var_inds, padding_mask):
    assert len(predictions.shape) == 3
    batch_size, seq_len, emb_dim = predictions.shape

    filtered_preds = predictions * var_inds.unsqueeze(-1) * ~(padding_mask.unsqueeze(-1))
    quadratic_penalty = torch.mul(filtered_preds, (1 - filtered_preds))
    penalty = torch.sum(quadratic_penalty) / (seq_len * emb_dim) # We do not divide by batch size as this penalty is element-wise, then later global loss is normalized anyways.

    return penalty

def compute_lin_regularizer_penalty(predictions, var_inds, padding_mask):
    assert len(predictions.shape) == 3
    batch_size, seq_len, emb_dim = predictions.shape

    filtered_preds = predictions * var_inds.unsqueeze(-1) * ~(padding_mask.unsqueeze(-1))
    linear_penalty = torch.min(filtered_preds, (1 - filtered_preds))
    penalty = torch.sum(linear_penalty) / (seq_len * emb_dim)

    return penalty


# def calculate_loss_and_accuracy(predictions, instance: CPM_instance, var_inds, labels=None):
def calculate_accuracy(predictions, instance: CPM_instance, var_inds, labels=None):
    # TODO: check training logic + log per instance logic, 
    # to determine if accuracy is actually being called for every single instance every single training iteration??
    # if it is, would sort of undermine my whole parallelization work, so would need to have some sort of log_iter hyperparam
    # like in representation learning, to decouple loss and accuracy, and avoid computing accuracy every single iteration!
    # (maybe don't even need it every batch? idk, usually accuracy more useful on validation data then on training, 
    # so at least have a flag to control it in hyperparam, including possibly a "gottagofast" metaflag that just disables
    # all unnecessary features such as visu, and training accuracy computation, etc...)

    constraint_acc, total_predictions = get_constraint_accuracy(predictions, instance)

    total_cell_predictions = torch.sum(var_inds).item()  # number of variables predicted

    if labels is not None:
        # if predictions_all is not None:
        #     #TODO: check what this actually did, and if will ever be used for generic or can be removed
        #     correct_cell_predictions, instances_solved, _ = get_label_accuracy(predictions_all, labels, instance.var_inds)
        # else:
        correct_cell_predictions, instances_solved, _ = get_label_accuracy(predictions, labels, var_inds)

        return {
            "constraint_accuracy": (constraint_acc, total_predictions),
            "label_accuracy": (correct_cell_predictions, total_cell_predictions),
            "instance_label_accuracy": (instances_solved, total_predictions),
            # note, the accuracy reported for sudoku in the paper is the instance accuracy
        }
    
    return {
        "constraint_accuracy": (constraint_acc, total_predictions),
    }
    

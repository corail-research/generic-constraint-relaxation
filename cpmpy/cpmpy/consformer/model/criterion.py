import numbers
import operator
import torch
from torch import nn
import torch.nn.functional as F

from cpmpy.expressions.globalfunctions import Multiplication
from cpmpy.expressions.variables import _NumVarImpl, NegBoolView
from cpmpy.expressions.globalconstraints import GlobalConstraint
from cpmpy.transformations.cse import CSEMap
from cpmpy.expressions.core import Comparison, Operator, Expression

from ..instance import CPM_instance, BOOL_BUILDER_OPS

SUPPORTED_CONSTRAINTS_LOSS = {"alldifferent", "!=", "gcc", "<", "<=", ">", ">=", "==", "and", "or", "->"}
PARALLELIZABLE_CONSTRAINTS_ADJ = {"!=", "<", "<=", ">", ">=", "==", "and", "or", "->"}
# Binary constraints (lhs op rhs), see _pairwise_constraint_loss. Fixed copy: PARALLELIZABLE_CONSTRAINTS_ADJ can be emptied to force sequential mode
POLARITY_CONSTRAINT_NAMES = frozenset(PARALLELIZABLE_CONSTRAINTS_ADJ)
# PARALLELIZABLE_CONSTRAINTS_FILTER = {"alldifferent", "gcc"}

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

# TODO: clarify which functions do a sum, or average by batch, or MSE, and eventually have a toggle to choose

# TODO: implement parallel versions of losses (with adj_mat, and with filter, when applicable)
# also if non-symetric adj_mat loss, then could use fact that adj_mat doesn't have to be symetric! (ex. adj[i][j]==1 would be "opposite" of adj[j][i]==1)
# EXAMPLE: instead of getting constrained_subset, should actually get whole matrix ? (then apply mask here or top level!)
# could also have a "static" computation (ex. compute all possibilities), and then seperate function aplpies adj_mat OR alldiff-style filter depending on situation


# TODO: have variant with sum(ReLU(x+y-1)) instead of dot(x, y)
def _notequal_loss(x, loss_dim):
    # This formulation would normally work with my parallelization "type 3"(?),
    # meaning it could be parallelized over assignments of same instance
    # (in other words, it assumes identical constraint is applied over all batch)
    # NOTE: no normalization, nor MSE done here.
    """
    loss should take in tensor of size (batch, subsequence_len, embed_size)
    when training sequentially, the batch dimension should be 1
    """
    assert len(x.shape) == 3
    batch_size, seq_len, emb_dim = x.shape

    mse_loss = nn.MSELoss()
    if seq_len != 2:
        raise Exception(f"Notequal constraint used over tensor of dimension {x.shape}, expects (batch_size | 1, 2, embed_dim)")

    x_lhs = x[:, 0, :]
    x_rhs = x[:, 1, :]

    if loss_dim == 0:
        loss = torch.sum(torch.min(x_lhs, x_rhs))
    elif loss_dim == 1:
        linear_err = torch.relu(x_lhs + x_rhs - 1)
        loss = torch.sum(linear_err)
    else:
        dot_products = torch.linalg.vecdot(x_lhs, x_rhs, dim=-1)
        # loss = mse_loss(dot_products, torch.zeros_like(dot_products))
        loss = torch.sum(dot_products)
    
    return loss

def _notequal_loss_parall(x, adj_matrix, loss_dim, x_rhs=None):
    """
        x (batch_size, seq_len, embed_size): lhs rows, x_rhs: rhs rows (same shape, defaults to x),
        adj_matrix (batch_size, seq_len, seq_len), adj[b, s, t] = 1 for the constraint x[s] != x_rhs[t]
    """
    # TODO: check if should be MSE, or if at least give option?
    # mse_loss = nn.MSELoss()
    assert len(x.shape) == 3
    x_rhs = x if x_rhs is None else x_rhs

    if loss_dim == 1:
        # Compute sum between all node pairs, then apply notequal's linear loss formula
        pairwise_sums = x.unsqueeze(2) + x_rhs.unsqueeze(1)
        pairwise_err = torch.relu(pairwise_sums - 1)
        pairwise_err = pairwise_err.sum(dim=-1)

        loss = torch.sum(pairwise_err * adj_matrix)

    elif loss_dim == 2:
        # Compute dot product between all node pairs
        dot_products = torch.bmm(x, x_rhs.transpose(1, 2))  # (batch, vertex_count, vertex_count)
        # Mask the dot products with the adjacency matrix
        loss = torch.sum(dot_products * adj_matrix)  # Only keep values for edges

    else: # loss_dim == 0:
        pairwise_mins = torch.min(x.unsqueeze(2), x_rhs.unsqueeze(1))
        pairwise_err = pairwise_mins.sum(dim=-1)

        loss = torch.sum(pairwise_err * adj_matrix)

    return loss


def _equal_loss_parall(x, adj_matrix, loss_dim, x_rhs=None):
    """
        x (batch_size, seq_len, embed_size): lhs rows, x_rhs: rhs rows (defaults to x),
        adj_matrix (batch_size, seq_len, seq_len)
    Violation of lhs == rhs is 1 - P(lhs == rhs), summed over the constrained pairs.
    """
    assert len(x.shape) == 3
    x_rhs = x if x_rhs is None else x_rhs
    if loss_dim == 2:
        agreement = torch.bmm(x, x_rhs.transpose(1, 2))
    else:
        agreement = _agreement(x.unsqueeze(2), x_rhs.unsqueeze(1), loss_dim)
    return torch.sum((1 - agreement) * adj_matrix)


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
    mse_loss = nn.MSELoss()
    # TODO: this loss function assumes seq_len==embed_size, should implement the other
    # THIS, for dom-het might be necessary?!

    x_sum_seq = x.sum(dim=1) # TODO: check size of x_sum_seq, should be batch*subseq=size of a line/block*embed
    # we want each number in x_sum_eq to be one.
    # Mean over the values, but SUM over the batch (copies/assignments), like every other constraint loss: the trainer
    # normalizes the total by (batch_size * augment_factor). (nn.MSELoss also averaged over the batch, which divided
    # this loss a second time, by the number of copies, so its value depended on how the copies were batched.)
    loss = ((x_sum_seq - 1) ** 2).mean(dim=-1).sum()

    return loss


# def _alldifferent_loss_heterogenous(x, loss_dim):
#     """
#     batch loss should take in tensor of size (n, seq_len, embed_size)
#     taken from definition when m>n, for use with heterogenous domains
#     """
#     # mse_loss = nn.MSELoss()
#     x_sum_seq = x.sum(dim=1)
#     loss_lhs = torch.relu(x_sum_seq - torch.ones_like(x_sum_seq))
#     loss_rhs = torch.abs(torch.ones_like(x_sum_seq) - x_sum_seq)

#     loss = loss_lhs + torch.mul(x_sum_seq, loss_rhs)

#     return torch.sum(loss)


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
    loss = torch.sum(torch.abs(targets - x_sum_seq) * ~ignore_inds)

    return loss

def _inequality_loss(x, mask):
    """
    x of size (n, seq_len, embed_size)
    """

    assert len(x.shape) == 3
    batch_size, seq_len, emb_dim = x.shape

    if seq_len != 2:
        raise Exception(f"Inequality constraint used over tensor of dimension {x.shape}, expects (batch_size | 1, 2, embed_dim)")

    x_lhs = x[:, 0, :]
    x_rhs = x[:, 1, :]

    # dot_products = torch.linalg.vecdot(x_lhs, x_rhs, dim=-1)
    ext_product = torch.einsum("bi,bj->bij", x_lhs, x_rhs)
    loss = torch.sum(ext_product * mask.view(1, emb_dim, emb_dim))

    return loss

def _inequality_loss_parall(x, adj_matrix, inequality_mask, x_rhs=None):
    """
        x (batch_size, seq_len, embed_size): lhs rows, x_rhs: rhs rows (defaults to x),
        adj_matrix (batch_size, seq_len, seq_len),
    """
    x_rhs = x if x_rhs is None else x_rhs
    batch_size, seq_len, embed_size = x.shape

    ext_products = torch.einsum("bsi,btj->bstij", x, x_rhs)
    violated_constraints = ext_products * adj_matrix.view(batch_size, seq_len, seq_len, 1, 1)

    loss = torch.sum(violated_constraints * inequality_mask.view(1, 1, 1, embed_size, embed_size))
    return loss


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
# comparisons ==, !=, <, ... and the operators and, or, -> nested in an expression) are combined, and also the top-level
# <, <=, >, >=, and, or, -> (the false mass of the same operation):
#   False (default): probabilistic view, weighted model counting, i.e. independent operands (product, like loss_dim 2),
#                    whatever the loss_dim;
#   True:            the t-norm of loss_dim, 0: comonotone (min), 1: countermonotone (Lukasiewicz), 2: independent (product).
#                    Gödel and Lukasiewicz then keep their usual behaviour: saturation (relu = 0) and gradients routed to one side of min.
# Only the top-level != and == follow loss_dim whatever use_nested_loss_dim.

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
    # A CDF whose total is slightly below 1 (rounding, ~1e-7 in float32) leaves a tail of U beyond its last value: like the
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


def _primitive_violation(cons_type, lhs, rhs, loss_dim, joint_ld, ineq_mask=None):
    """
    Violation of (lhs cons_type rhs), summed. and / or / ->: lhs, rhs are probabilities of being true, otherwise distributions
    over the augmented domain (last dim). != and == follow loss_dim, the ordered comparisons and boolean operators joint_ld.
    """
    if cons_type == "!=":
        return _agreement(lhs, rhs, loss_dim).sum()
    if cons_type == "==":
        return (1 - _agreement(lhs, rhs, loss_dim)).sum()
    if cons_type in ("and", "or", "->"):
        return _bool_violation(cons_type, lhs, rhs, joint_ld).sum()
    if ineq_mask is None:
        ineq_mask = get_inequality_loss_mask(cons_type, lhs.shape[-1], lhs.device).to(lhs.dtype)
    return _joint_mass(lhs, rhs, joint_ld, ineq_mask).sum()


def _pairwise_constraint_loss(X, P, cons, instance: CPM_instance, loss_dim: int, use_nested_loss_dim=False):
    """
    Loss of a single binary constraint (lhs op rhs) of a type in PARALLELIZABLE_CONSTRAINTS_ADJ, over the A copies of X (A, n_int_rows, D)
    and P (A, n_bool_cols). Sequential reference of calculate_parallel_loss: operands are located one constraint at a time
    (in lhs/rhs order, with negations and constants), instead of edge lists.
    """
    lb = instance.aug_merged_domain_min
    operands = [(2, int(arg), False) if isinstance(arg, numbers.Integral) else instance.get_operand(arg) for arg in cons.args]
    assert len(operands) == 2, f"Binary constraint expected, got {cons}"
    fetch = _fetch_prob if cons.name in ("and", "or", "->") else _fetch_dist
    lhs, rhs = (fetch(X, P, o, lb) for o in operands)
    return _primitive_violation(cons.name, lhs, rhs, loss_dim, _joint_ld(loss_dim, use_nested_loss_dim))


# Computes the generic loss of all non-parallelizable constraints, sequentially
def calculate_sequential_loss(predictions, instance: CPM_instance, loss_dim: int, bool_probs=None, use_nested_loss_dim=False):
    """
    predictions: X (A, n_int_rows, D) from build_augmented_predictions, bool_probs: its P (A, n_bool_cols)
    (only needed if a constraint of a type in PARALLELIZABLE_CONSTRAINTS_ADJ is computed here, see below).
    Constraints of a type in PARALLELIZABLE_CONSTRAINTS_ADJ are skipped, they are computed by calculate_parallel_loss.
    Emptying that set makes this function compute every constraint, one at a time (sequential reference of the parallel loss).
    use_nested_loss_dim: see _joint_ld (False: product, True: t-norm of loss_dim).
    """
    constraints, var_list = instance.constraints, instance.int_row  # var -> row of the integer tensor
    batch_size, n_vars, embed_size = predictions.size()
    loss = torch.zeros((), device=predictions.device, dtype=predictions.dtype)
    if bool_probs is None:
        bool_probs = torch.zeros(batch_size, instance.n_bool_cols, device=predictions.device, dtype=predictions.dtype)
    # TODO: some constraints could be brought to parallel, using instance mask filter object
    for cons in constraints:
        if cons.name in PARALLELIZABLE_CONSTRAINTS_ADJ:
            continue
        if cons.name in POLARITY_CONSTRAINT_NAMES:
            loss += _pairwise_constraint_loss(predictions, bool_probs, cons, instance, loss_dim, use_nested_loss_dim)
            continue

        args_synthetic_vars = instance.get_ordered_direct_var_dependencies(cons)
        # TODO: (more long term) will have to think of optimizations, because every single iteration will have a for loop over all constraints
        # example, if all my constraints were linear combinations of vars (or at most of products of vars),
        # then could build a constant matrix of coefs that can just be applied to all variables to compute loss quickly, for whole batch

        if isinstance(cons, GlobalConstraint) and cons.name == 'alldifferent':
            mask = get_constraint_variables_mask(predictions, args_synthetic_vars, var_list)
            # TODO: rm masked select to use instance.mask_matrices.
            constrained_subset = torch.masked_select(predictions, mask).reshape(batch_size, -1, embed_size)

            loss += _alldifferent_loss(constrained_subset, loss_dim)

            # TODO: if refactoring loss logic to be directly in constraint object, should be here:
            # loss += cons.get_training_loss(constrained_subset)

        elif isinstance(cons, GlobalConstraint) and cons.name == 'gcc':
            vars, vals, occ = cons._args
            mask = get_constraint_variables_mask(predictions, vars, var_list)
            constrained_subset = torch.masked_select(predictions, mask).reshape(batch_size, -1, embed_size)

            expanded_occurences = torch.zeros(predictions.shape[-1]).to(predictions.device)
            ignore_inds = torch.ones(predictions.shape[-1]).to(torch.bool).to(predictions.device)
            for i,v in enumerate(vals):
                # TODO: ideally have this check when creating instances, then don't check again
                if v not in range(instance.domain_lb, instance.domain_ub+1):
                    raise Exception(f"Invalid GlobalCardinality constraint, value {v} out of variables domain.")
                v_idx = v - instance.aug_merged_domain_min
                expanded_occurences[v_idx] = occ[i]
                ignore_inds[v_idx] = False

            loss += _cardinality_loss(constrained_subset, expanded_occurences, ignore_inds)

        else:
            raise Exception(f"Constraint {cons} is unknown (type: {type(cons)}; name: {cons.name})")

    return loss

def _concat_edges(instances, cons_type, key, int_offsets, bool_offsets):
    """
    Concatenates the edges (cons_type, key) of all instances, shifting their local row/column indices
    to the position of the instance's block in the concatenated tensors. Returns cpu tensors lhs, rhs, lneg, rneg.
    """
    lkind, rkind = key
    offsets = (int_offsets, bool_offsets, None)  # indexed by operand kind, constants (kind 2) are not shifted
    lhs, rhs, lneg, rneg = [], [], [], []
    for i, instance in enumerate(instances):
        edges = instance.edges.get(cons_type, {}).get(key)
        if edges is None:
            continue
        lhs.append(edges["lhs"] + offsets[lkind][i])
        rhs.append(edges["rhs"] + (offsets[rkind][i] if rkind != 2 else 0))
        lneg.append(edges["lneg"])
        rneg.append(edges["rneg"])
    return torch.cat(lhs), torch.cat(rhs), torch.cat(lneg), torch.cat(rneg)


def _edge_operand(X, P, kind, idx, neg, has_neg, lb):
    """
    Distribution over the augmented domain of one operand of every edge: (A, E, D), or (1, E, D) for constants.
    X (A, n_int_rows, D), P (A, n_bool_cols), idx / neg (E,), has_neg: python bool, whether any of neg is set.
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
    """P(literal is true) of one operand of every edge: (A, E)."""
    p = X[:, idx, 1 - lb] if kind == 0 else P[:, idx]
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


def calculate_parallel_loss(aug_preds, instances: list[CPM_instance], loss_dim: int, use_nested_loss_dim=False):
    """
    aug_preds: either the concatenated (X, P) of all instances, as returned by build_augmented_predictions_batched,
    or one (X, P) per instance, as returned by build_augmented_predictions (concatenated here), with the same number A of copies.
    Instances can have different sizes: their blocks are concatenated along the row axis (no padding), and every constraint
    of a parallelizable type is an edge between two rows (see CPM_instance.edges), whose loss is computed in one go over
    all edges of all instances and all copies. Memory is O(A * n_edges * D), instead of O(A * n_rows^2 * D)
    (the joints of the ordered comparisons are never materialized, see _joint_mass).
    use_nested_loss_dim: see _joint_ld (False: product, True: t-norm of loss_dim).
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

    int_offsets, bool_offsets, n_int, n_bool = augmented_offsets(instances)
    assert X.shape[1] == n_int and P.shape[1] == n_bool, "Augmented predictions do not match the instances' layout"

    loss = torch.zeros((), device=device, dtype=X.dtype)
    joint_ld = _joint_ld(loss_dim, use_nested_loss_dim)
    cons_types = extract_constraint_names(instances)
    for cons_type in (cons_types & PARALLELIZABLE_CONSTRAINTS_ADJ):
        keys = set().union(*[instance.edges.get(cons_type, {}).keys() for instance in instances])
        ineq_mask = get_inequality_loss_mask(cons_type, emb_dim, device).to(X.dtype) if cons_type in ('<=', '<', '>', '>=') else None
        fetch = _edge_literal if cons_type in ("and", "or", "->") else _edge_operand
        for key in keys:
            lhs, rhs, lneg, rneg = _concat_edges(instances, cons_type, key, int_offsets, bool_offsets)
            has_lneg, has_rneg = bool(lneg.any()), bool(rneg.any())  # checked on cpu, before sending to the device
            lhs, rhs, lneg, rneg = lhs.to(device), rhs.to(device), lneg.to(device), rneg.to(device)
            x_l = fetch(X, P, key[0], lhs, lneg, has_lneg, lb)
            x_r = fetch(X, P, key[1], rhs, rneg, has_rneg, lb)
            loss += _primitive_violation(cons_type, x_l, x_r, loss_dim, joint_ld, ineq_mask)

    return loss

def calculate_decomposed_loss(predictions, instance: CPM_instance, loss_dim: int):
    #####       ... THEN can actually compute loss on constraints, once all IV/BVs are defined!

        # (1) Build up all synthetics vars: DONE

        # (2) Determine which constraints actually cause a "loss": i think is **self.decomposed_cons** instead of self.cosntraints!

        # (3) DEAL WITH NEGATIVE BOOLS PROPERLY (cuz cse map puts them in standard >= form)
        #       --> addendum to (1), after fetching index of var, need to "remember" when to apply not (just flipping the "2d" tensor, cuz bool right? but if domain is merged, then would need an actual formula to switch, or **1-x** or something! [* assuming we are sure it was properly filtered to only have 0/1 values, and to have been normalized to sum to 1!!])
        # just like it's done in the var building already

        # (4) Other points: no duplicated constraints (what's used from decomp/flat map to build aux vars shouldn't be computed again in Loss!!)

    # Need to have list of "lossy" constraints!
    #       aka remaining constraints that weren't builders! (aka that weren't processed in queues/dag_builder...)

    #     # add/sum/sub and sumw/mul by a constant for now
    #         # expand new lb/ub, and just combine values that are semantically the same to create the new "distribution" of values after combination (or ideally create a mask/system to be able to use matrix computations, kinda like for noteq's parallelized loss, so can create synthetics for whole batch if static model)
    #     # basic bool logic, but mb -> (implication) and == (equiv.) / != might be enough? in any case these 2(/3) would clear up a lot of aux. vars in the DAG of simple constraints
    #     # then later: MAYBE Element or other globalfunction, etc....

    # # once all is done, padding so all vars+synthetics in same range, and should theoretically be able to compute relax. on all the remaining constraints
    #     # (ex. alldiff, noteqs between expressions now reduced to a synth., ...)
    #     # also a lot of ineqs and stuff, careful that my computations are well differentiable with all my synthetics (diff. w.r.t. base vars of course)
    #     # and MAYBE need relaxed loss for AND/OR/-> to be implemented?!

    # ###############################################################################

    # NOTES:
    #     # expand new lb/ub, and just combine values that are semantically the same to create the new "distribution" of values after combination (or ideally create a mask/system to be able to use matrix computations, kinda like for noteq's parallelized loss, so can create synthetics for whole batch if static model)
    #     # basic bool logic, but mb -> (implication) and == (equiv.) / != might be enough? in any case these 2(/3) would clear up a lot of aux. vars in the DAG of simple constraints
    #     # then MAYBE Element or other globalfunction, etc....

    # # once all is done, padding so all vars+synthetics in same range, and should theoretically be able to compute relax. on all the remaining constraints that weren't popped out of queue 
    #     # (ex. alldiff, noteqs between expressions now reduced to a synth., ...)
    #     # also a lot of ineqs and stuff, careful that my computations are well differentiable with all my synthetics (diff. w.r.t. base vars of course)
    #     # and MAYBE need relaxed loss for AND/OR/-> to be implemented?!
    # ###############################################################################
    # ###############################################################################

    predictions = torch.softmax(torch.rand(1, instance.max_var_count, instance.merged_domain_size), dim=-1)
    aug_predictions = build_augmented_predictions(predictions, instance)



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
    """(A, D) distribution of an operand (kind, idx, negated), as a copy: X and P are later modified in place."""
    kind, idx, neg = operand
    D = X.shape[-1]
    if kind == 0:
        d = X[:, idx].clone()
        return _negated_rows(d, lb) if neg else d
    if kind == 1:
        p = P[:, idx].clone()
        return _bool_to_dist(1 - p if neg else p, lb, D)
    col = idx - lb
    if not 0 <= col < D:
        raise Exception(f"Constant {idx} is outside of the augmented domain.")
    return F.one_hot(torch.tensor(col, device=X.device), D).to(X.dtype).unsqueeze(0).expand(X.shape[0], D)


def _fetch_prob(X, P, operand, lb):
    """(A,) probability that an operand (kind, idx, negated) is true, as a copy: X and P are later modified in place."""
    kind, idx, neg = operand
    if kind == 0:
        p = X[:, idx, 1 - lb].clone()
    elif kind == 1:
        p = P[:, idx].clone()
    else:
        p = torch.full((X.shape[0],), float(idx), device=X.device, dtype=X.dtype)
    return 1 - p if neg else p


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

    operands = []
    for arg in expr.args:
        if isinstance(arg, (list, tuple)) and len(arg) == 1:
            arg = arg[0]

        if isinstance(arg, numbers.Integral):   # int, bool
            operands.append((2, int(arg), False))
        elif isinstance(arg, Expression):       # variable, ~variable or sub-expression
            operands.append(instance.get_operand(arg))
        else:
            raise Exception(f"Error, argument inside primitive builder is None or unknown to cse_map. Expr: {arg}")

    name = expr.name
    if len(operands) == 1:
        if isinstance(expr, Operator) and name == '-':
            return _neg(_fetch_dist(X, P, operands[0], lb), lb)
    elif len(operands) == 2:
        if isinstance(expr, Operator) and name in ('and', 'or', '->'):
            return 1 - _bool_violation(name, _fetch_prob(X, P, operands[0], lb), _fetch_prob(X, P, operands[1], lb), ld)

        lhs, rhs = (_fetch_dist(X, P, o, lb) for o in operands)
        values = torch.arange(lhs.shape[-1], device=lhs.device) + lb
        if isinstance(expr, Operator) and name == 'sum':
            return _push_forward(lhs, rhs, values[:, None] + values[None, :], lb, ld)
        if isinstance(expr, Operator) and name == 'sub':
            return _push_forward(lhs, rhs, values[:, None] - values[None, :], lb, ld)
        if (isinstance(expr, Operator) and name == 'wsum' and len(expr.args[0]) == 1) or (isinstance(expr, Multiplication) and name == 'mul'):
            return _push_forward(lhs, rhs, values[:, None] * values[None, :], lb, ld)
        # the comparisons below are boolean: only the probability of being true is kept
        if isinstance(expr, Comparison) and name in ('<=', '<', '>=', '>'):
            return _joint_mass(lhs, rhs, ld, 1 - get_inequality_loss_mask(name, lhs.shape[-1], lhs.device).to(lhs.dtype))
        if isinstance(expr, Comparison) and name == '==':
            return _agreement(lhs, rhs, ld)
        if isinstance(expr, Comparison) and name == '!=':
            return 1 - _agreement(lhs, rhs, ld)

    elif isinstance(expr, Operator) and name == 'sum':  # n-ary sum: left fold of binary sums
        total = _fetch_dist(X, P, operands[0], lb)
        values = torch.arange(total.shape[-1], device=total.device) + lb
        for o in operands[1:]:
            total = _push_forward(total, _fetch_dist(X, P, o, lb), values[:, None] + values[None, :], lb, ld)
        return total

    raise Exception(f"No known decomposition found synthetic var building. Expr: {expr}")


def _push_forward(lhs, rhs, out_values, lb, ld):
    """
    Distribution (..., D) of f(lhs, rhs): the joint mass of every pair of values (u, v) goes to out_values[u, v] = f(u, v).
    Materializes the dense joint (..., D, D): used by the per-instance builder (reference) and for the product of two variables.
    """
    lhs, rhs = torch.broadcast_tensors(lhs, rhs)
    joint = _coupling_joint(lhs, rhs, ld).flatten(-2)
    cols = (out_values - lb).flatten()
    inside = (cols >= 0) & (cols < lhs.shape[-1])
    assert torch.all(joint[..., ~inside].abs() < 1e-7), "The augmented domain would discard non-zero probability mass!"
    return torch.zeros_like(lhs).scatter_add_(-1, cols[inside].expand(*lhs.shape[:-1], -1), joint[..., inside])


def _neg(x, lb):
    """Distribution (..., D) of -x."""
    cols = -2 * lb - torch.arange(x.shape[-1], device=x.device)
    inside = (cols >= 0) & (cols < x.shape[-1])
    assert torch.all(x[..., ~inside].abs() < 1e-7), "Negation would discard non-zero probability mass!"
    return torch.zeros_like(x).scatter_add_(-1, cols[inside].expand(*x.shape[:-1], -1), x[..., inside])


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
    assert torch.all((full * dropped).abs() < 1e-7), "The augmented domain would discard non-zero probability mass!"
    return full.gather(-1, cols.clamp(0, L - 1).expand(*full.shape[:-1], D)) * valid


def _map_row(row, cols):
    """Distribution of f(x) for x ~ row (..., D): the mass of column c goes to column cols[..., c] (an operand is a constant)."""
    D = row.shape[-1]
    inside = (cols >= 0) & (cols < D)
    assert torch.all((row * ~inside).abs() < 1e-7), "The augmented domain would discard non-zero probability mass!"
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
    assert torch.all((lengths * ~inside).abs() < 1e-7), "The augmented domain would discard non-zero probability mass!"
    return lengths.new_zeros(*lengths.shape[:-1], D).scatter_add_(-1, cols.clamp(0, D - 1), lengths * inside)


_INT_OPS = {"sub": operator.sub, "mul": operator.mul}


def _builder_group(X, P, op, kinds, idx, neg, lb, ld):
    """
    Values of the E synthetic variables of one group of CPM_instance.builder_ops (concatenated over instances): (A|1, E, D)
    distributions for integer operations, (A|1, E) probabilities of being true for boolean ones.
    idx, neg: (E, n) cpu tensors, operand k being a row of X (kind 0), a column of P (kind 1), or the constant idx (kind 2).
    """
    device, D = X.device, X.shape[-1]
    has_neg = neg.any(0).tolist()  # checked on cpu, before sending to the device
    idx_d, neg_d = idx.to(device), neg.to(device)

    def dist(k):
        if kinds[k] == 2:
            cols = idx[:, k] - lb
            if bool(((cols < 0) | (cols >= D)).any()):
                raise Exception(f"A constant of an expression ({op}) is outside of the augmented domain.")
            return F.one_hot(cols.to(device), D).to(X.dtype).unsqueeze(0)
        return _edge_operand(X, P, kinds[k], idx_d[:, k], neg_d[:, k], has_neg[k], lb)

    def literal(k):
        if kinds[k] == 2:
            return idx_d[:, k].to(X.dtype).unsqueeze(0)
        return _edge_literal(X, P, kinds[k], idx_d[:, k], neg_d[:, k], has_neg[k], lb)

    if op in ("and", "or", "->"):
        return 1 - _bool_violation(op, literal(0), literal(1), ld)
    if op == "neg":
        return _neg(dist(0), lb)
    if op in ("==", "!="):
        agreement = _agreement(dist(0), dist(1), ld)
        return agreement if op == "==" else 1 - agreement
    if op in ("<=", "<", ">=", ">"):
        return _joint_mass(dist(0), dist(1), ld, 1 - get_inequality_loss_mask(op, D, device).to(X.dtype))

    constants = [k for k, kind in enumerate(kinds) if kind == 2]
    if op == "sum":
        rows = [dist(k) for k, kind in enumerate(kinds) if kind != 2]
        constant = idx[:, constants].sum(1) if constants else torch.zeros(idx.shape[0], dtype=torch.long)
        return _sum_of_rows(rows, [lb] * len(rows), constant.to(device), lb, ld, D, X.dtype)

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
        out.append(group["out"] + (bool_offsets[i] if op in BOOL_BUILDER_OPS else int_offsets[i]))
    return torch.cat(idx), torch.cat(neg), torch.cat(out)


def build_augmented_predictions_batched(predictions, instances: list[CPM_instance], loss_dim: int = 2, use_nested_loss_dim=False):
    """
    Synthetic variables of a batch of instances (possibly all different), computed in one go: same values as
    build_augmented_predictions on each instance, but with one group of tensor operations per (level, operation, operand kinds)
    for the whole batch, and without materializing the dense joints (O(D) memory per node instead of O(D^2)).
    predictions: (B, A, max_var_count, merged_domain_size), or a list of B (A, max_var_count, merged_domain_size), one per instance.
    Returns the concatenated (X, P): X (A, sum of n_int_rows, D), P (A, sum of n_bool_cols), the block of instance i starting at
    augmented_offsets(instances)[0][i] / [1][i] (see split_augmented_predictions). Accepted as is by calculate_parallel_loss.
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

    # base variables: one gather of the first var_count rows of every instance, written at the instance's offset
    src_b = torch.cat([torch.full((inst.var_count,), i, dtype=torch.long) for i, inst in enumerate(instances)])
    src_r = torch.cat([torch.arange(inst.var_count) for inst in instances])
    dst = src_r + torch.tensor(int_offsets, dtype=torch.long)[src_b]
    left_pad = merged_lb - lb
    base = predictions.transpose(0, 1)[:, src_b.to(device), src_r.to(device)]  # (A, n_base, emb)
    X = predictions.new_zeros(A, n_int, D)
    X[:, dst.to(device)] = F.pad(base, (left_pad, D - left_pad - emb))
    P = predictions.new_zeros(A, n_bool)

    for level in range(max(len(inst.builder_ops) for inst in instances)):
        keys = set().union(*[inst.builder_ops[level].keys() for inst in instances if level < len(inst.builder_ops)])
        for key in keys:
            op, kinds = key
            idx, neg, out = _concat_builder_ops(instances, level, key, int_offsets, bool_offsets)
            values = _builder_group(X, P, op, kinds, idx, neg, lb, ld)
            # in place, like the per-instance builder: the operands were gathered as copies, X / P values are not saved for backward
            if op in BOOL_BUILDER_OPS:
                P[:, out.to(device)] = values.expand(A, -1)
            else:
                X[:, out.to(device)] = values.expand(A, -1, -1)
    return X, P


def _equal_loss(x, loss_dim):
    """x (batch, 2, D). Violation = 1 - P(lhs == rhs)."""
    return (1 - _agreement(x[:, 0, :], x[:, 1, :], loss_dim)).sum()


def extract_constraint_names(instances: list[CPM_instance]):
    # TODO: eventually if needed, can use this logic for model compatibility / supported problem -checks
    # TODO: mb centralize this logic of getting all types, so not recomputed each iter
    types_list = [instance.constraint_types for instance in instances]
    return set().union(*types_list)

def get_constraint_variables_mask(x_batched: torch.Tensor, cons_args: list, var_list: dict):  # var_list: var -> row of x_batched
    # TODO: NOW replace this mask computation with instance.mask_matrices or whtvr
    mask = torch.zeros_like(x_batched).to(torch.bool)
    # indexes = []
    for var in cons_args:
        # TEMP: TODO: should be completely changed once the proper system of vars/constants/builder cons/... is built
        if not isinstance(var, _NumVarImpl):
            continue
        if var not in var_list:
            raise Exception(f"Variable {var} is a boolean synthetic variable, which is not stored as a distribution (needed by this constraint).")
        idx  = var_list[var]
        mask[:,idx] = 1
    # https://stackoverflow.com/questions/63928630/how-to-retain-2d-or-more-shape-when-using-pytrorch-masked-select ?
    # TODO: this returns a 1D tensor. can it be view/reshape() as the proper size with batch_size x n_vars x embed_size?
    #       also, might need to manually broadcast(/scatter?) the mask selecting variables, so that the dimensions of one-hot follow selection.
            # OR just bring back to regular numbers here, seeing as there shouldnt be any undefined at the point where loss is evaluated
    return mask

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
    

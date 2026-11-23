import numbers
import torch
from torch import nn
import torch.nn.functional as F

from cpmpy.expressions.globalfunctions import Multiplication
from cpmpy.expressions.variables import _NumVarImpl, NegBoolView
from cpmpy.expressions.globalconstraints import GlobalConstraint
from cpmpy.transformations.cse import CSEMap
from cpmpy.expressions.core import Comparison, Operator, Expression

from ..instance import CPM_instance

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
        pairwise_err = torch.relu(pairwise_sums - 0.8)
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
        agreement = _tnorm_loss(x.unsqueeze(2), x_rhs.unsqueeze(1), loss_dim).sum(dim=-1)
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


# def _alldifferent_loss_heterogenous(x):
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

    return ineq_mask

def _pairwise_constraint_loss(X, P, cons, instance: CPM_instance, loss_dim: int):
    """
    Loss of a single binary constraint (lhs op rhs) of a type in PARALLELIZABLE_CONSTRAINTS_ADJ, over the A copies of X (A, n_int_rows, D)
    and P (A, n_bool_cols). Sequential reference of calculate_parallel_loss: operands are located one constraint at a time
    (in lhs/rhs order, with negations and constants), and the per-constraint loss functions are used, instead of edge lists.
    """
    lb = instance.aug_merged_domain_min
    operands = [(2, int(arg), False) if isinstance(arg, numbers.Integral) else instance.get_operand(arg) for arg in cons.args]
    assert len(operands) == 2, f"Binary constraint expected, got {cons}"

    if cons.name in ("and", "or", "->"):
        p_l, p_r = _fetch_prob(X, P, operands[0], lb), _fetch_prob(X, P, operands[1], lb)
        if cons.name == "and":
            return (1 - p_l * p_r).sum()
        if cons.name == "or":
            return ((1 - p_l) * (1 - p_r)).sum()
        return _implication_loss(p_l, 1 - p_r, 2)  # "->": product, as in calculate_parallel_loss

    pair = torch.stack([_fetch_dist(X, P, o, lb) for o in operands], dim=1)  # (A, 2, D)
    if cons.name == "!=":
        return _notequal_loss(pair, loss_dim)
    if cons.name == "==":
        return _equal_loss(pair, loss_dim)
    if cons.name in ('<=', '<', '>', '>='):
        return _inequality_loss(pair, get_inequality_loss_mask(cons.name, pair.shape[-1], pair.device).to(pair.dtype))
    raise Exception(f"Constraint {cons} is not a known binary constraint (name: {cons.name})")


# Computes the generic loss of all non-parallelizable constraints, sequentially
def calculate_sequential_loss(predictions, instance: CPM_instance, loss_dim: int, bool_probs=None):
    """
    predictions: X (A, n_int_rows, D) from build_augmented_predictions, bool_probs: its P (A, n_bool_cols)
    (only needed if a constraint of a type in PARALLELIZABLE_CONSTRAINTS_ADJ is computed here, see below).
    Constraints of a type in PARALLELIZABLE_CONSTRAINTS_ADJ are skipped, they are computed by calculate_parallel_loss.
    Emptying that set makes this function compute every constraint, one at a time (sequential reference of the parallel loss).
    """
    constraints, var_list = instance.constraints, instance.int_row  # var -> row of the integer tensor
    batch_size, n_vars, embed_size = predictions.size()
    loss = torch.tensor(0.0).to(predictions.device)
    if bool_probs is None:
        bool_probs = torch.zeros(batch_size, instance.n_bool_cols, device=predictions.device, dtype=predictions.dtype)
    # TODO: some constraints could be brought to parallel, using instance mask filter object
    for cons in constraints:
        if cons.name in PARALLELIZABLE_CONSTRAINTS_ADJ:
            continue
        if cons.name in POLARITY_CONSTRAINT_NAMES:
            loss += _pairwise_constraint_loss(predictions, bool_probs, cons, instance, loss_dim)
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


def calculate_parallel_loss(aug_preds, instances: list[CPM_instance], loss_dim: int):
    """
    aug_preds: one (X, P) per instance, as returned by build_augmented_predictions, with the same number A of copies.
    Instances can have different sizes: their blocks are concatenated along the row axis (no padding), and every constraint
    of a parallelizable type is an edge between two rows (see CPM_instance.edges), whose loss is computed in one go over
    all edges of all instances and all copies. Memory is O(A * n_edges * D), instead of O(A * n_rows^2 * D).
    """
    assert len(aug_preds) == len(instances), f"{len(aug_preds)} prediction batches for {len(instances)} instances"
    X = aug_preds[0][0] if len(aug_preds) == 1 else torch.cat([x for x, _ in aug_preds], dim=1)
    P = aug_preds[0][1] if len(aug_preds) == 1 else torch.cat([p for _, p in aug_preds], dim=1)
    device = X.device
    lb = instances[0].aug_merged_domain_min
    emb_dim = X.shape[-1]

    int_offsets, bool_offsets = [], []
    n_int = n_bool = 0
    for instance in instances:
        int_offsets.append(n_int)
        bool_offsets.append(n_bool)
        n_int += instance.n_int_rows
        n_bool += instance.n_bool_cols
    assert X.shape[1] == n_int and P.shape[1] == n_bool, "Augmented predictions do not match the instances' layout"

    loss = torch.tensor(0.0).to(device)
    cons_types = extract_constraint_names(instances)
    for cons_type in (cons_types & PARALLELIZABLE_CONSTRAINTS_ADJ):
        keys = set().union(*[instance.edges.get(cons_type, {}).keys() for instance in instances])
        ineq_mask = get_inequality_loss_mask(cons_type, emb_dim, device).to(X.dtype) if cons_type in ('<=', '<', '>', '>=') else None
        for key in keys:
            lhs, rhs, lneg, rneg = _concat_edges(instances, cons_type, key, int_offsets, bool_offsets)
            has_lneg, has_rneg = bool(lneg.any()), bool(rneg.any())  # checked on cpu, before sending to the device
            lhs, rhs, lneg, rneg = lhs.to(device), rhs.to(device), lneg.to(device), rneg.to(device)

            if cons_type in ("and", "or", "->"):
                p_l = _edge_literal(X, P, key[0], lhs, lneg, has_lneg, lb)
                p_r = _edge_literal(X, P, key[1], rhs, rneg, has_rneg, lb)
                if cons_type == "and":
                    violated = 1 - p_l * p_r
                elif cons_type == "or":
                    violated = (1 - p_l) * (1 - p_r)
                else:  # "->" is violated when lhs is true and rhs is false
                    violated = p_l * (1 - p_r)
                loss += violated.sum()
                continue

            x_l = _edge_operand(X, P, key[0], lhs, lneg, has_lneg, lb)
            x_r = _edge_operand(X, P, key[1], rhs, rneg, has_rneg, lb)
            if cons_type == "!=":
                if loss_dim == 1:
                    loss += torch.relu(x_l + x_r - 1).sum()
                elif loss_dim == 2:
                    loss += (x_l * x_r).sum()
                else:
                    loss += torch.min(x_l, x_r).sum()
            elif cons_type == "==":
                loss += (1 - _tnorm_loss(x_l, x_r, loss_dim).sum(dim=-1)).sum()
            else:  # <, <=, >, >=
                loss += ((x_l @ ineq_mask) * x_r).sum()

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



def build_augmented_predictions(predictions, instance: CPM_instance):
    """
    Computes every synthetic variable of instance.aux_vars_dag, level by level, in the instance's packed layout.
    predictions: (A, max_var_count, merged_domain_size), one probability vector per base variable, for A copies of the instance.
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

    for level in instance.aux_vars_dag:
        # TODO: this could be parallelized, per level
        for var, expr in level:
            out = _build_primitive(X, P, expr, instance)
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


def _build_primitive(X: torch.Tensor, P: torch.Tensor, expr, instance: CPM_instance):
    """
    Distribution (A, D) of an integer expression, or probability (A,) of a boolean expression, of which the arguments
    are base/synthetic variables (or constants) located in X and P.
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

    if len(operands) == 1:
        if isinstance(expr, Operator) and expr.name == '-':
            return _neg(_fetch_dist(X, P, operands[0], lb).unsqueeze(1), lb)[:, 0]
    elif len(operands) == 2:
        if isinstance(expr, Operator) and expr.name in ('and', 'or', '->'):
            return _bool_op_prob(_fetch_prob(X, P, operands[0], lb), _fetch_prob(X, P, operands[1], lb), expr.name)

        arg_rows = torch.stack([_fetch_dist(X, P, o, lb) for o in operands], dim=1)  # (A, 2, D)
        # Sanity check here: confirm that each row in arg_rows has proper sum=1, and if bool has only 0 and 1 spots with non zero

        if isinstance(expr, Operator) and expr.name == 'sum':
            return _add(arg_rows, lb)[:, 0]
        if isinstance(expr, Operator) and expr.name == 'wsum' and len(expr.args[0]) == 1:
            return _mul(arg_rows, lb)[:, 0]
        elif isinstance(expr, Operator) and expr.name == 'sub':
            return _sub(arg_rows, lb)[:, 0]
        elif isinstance(expr, Multiplication) and expr.name == 'mul':
            return _mul(arg_rows, lb)[:, 0]
        # the comparisons below are boolean: only the probability of being true is kept
        elif isinstance(expr, Comparison) and expr.name in {'<=', '<', '>=', '>'}:
            return _ineq(arg_rows, lb, op=expr.name)[:, 0, 1 - lb]
        elif isinstance(expr, Comparison) and expr.name == '==':
            return _eq(arg_rows, lb)[:, 0, 1 - lb]
        elif isinstance(expr, Comparison) and expr.name == '!=':
            return _noteq(arg_rows, lb)[:, 0, 1 - lb]

    elif len(operands) > 2:
        arg_rows = torch.stack([_fetch_dist(X, P, o, lb) for o in operands], dim=1)  # (A, n_args, D)
        if isinstance(expr, Operator) and expr.name == 'sum':
            return _sum(arg_rows, lb)[:, 0]

    raise Exception(f"No known decomposition found synthetic var building. Expr: {expr}")

def _bool_op_prob(p, q, op):
    """P(p op q) for independent boolean literals, given as probabilities of being true."""
    if op == "and":
        return p * q
    if op == "or":
        return 1 - (1 - p) * (1 - q)
    if op == "->":
        return 1 - p * (1 - q)
    raise ValueError(f"Unknown operation: {op}")

def _add(x, lb):
    assert len(x.shape) == 3
    assert x.shape[1] == 2

    lhs = x[:, 0]
    rhs = x[:, 1]
    B, d = lhs.shape

    products = (lhs.unsqueeze(2) * rhs.unsqueeze(1)).flatten(1)
    indices = (
        torch.arange(d, device=x.device)[:, None] +
        torch.arange(d, device=x.device)[None, :] +
        lb
    ).flatten()

    mask = (indices >= 0) & (indices < d)
    # Ensure no probability mass is discarded
    assert torch.all(products[:, ~mask].abs() < 1e-7), \
        "Truncation would discard non-zero probability mass!"

    result = torch.zeros_like(lhs)
    result.scatter_add_(
        1,
        indices[mask].unsqueeze(0).expand(B, -1),
        products[:, mask]
    )

    return result.unsqueeze(1)

def _neg(x, lb):
    assert x.ndim == 3 and x.shape[1] == 1

    B, d = x[:, 0].shape
    indices = -2 * lb - torch.arange(d, device=x.device)

    mask = (indices >= 0) & (indices < d)

    assert torch.all(x[:, 0, ~mask].abs() < 1e-7), \
        "Negation would discard non-zero probability mass!"

    result = torch.zeros_like(x[:, 0])
    result.scatter_add_(
        1,
        indices[mask].expand(B, -1),
        x[:, 0, mask]
    )

    return result.unsqueeze(1)

def _sub(x, lb):
    assert x.ndim == 3 and x.shape[1] == 2

    lhs, rhs = x[:, 0], x[:, 1]
    B, d = lhs.shape

    products = (lhs.unsqueeze(2) * rhs.unsqueeze(1)).flatten(1)

    indices = (
        torch.arange(d, device=x.device)[:, None]
        - torch.arange(d, device=x.device)[None, :]
        - lb
    ).flatten()

    mask = (indices >= 0) & (indices < d)

    assert torch.all(products[:, ~mask].abs() < 1e-7), \
        "Subtraction would discard non-zero probability mass!"

    result = torch.zeros_like(lhs)
    result.scatter_add_(
        1,
        indices[mask].unsqueeze(0).expand(B, -1),
        products[:, mask]
    )

    return result.unsqueeze(1)

def _mul(x, lb):
    assert len(x.shape) == 3
    assert x.shape[1] == 2
    lhs = x[:, 0]
    rhs = x[:, 1]
    B, d = lhs.shape

    products = (lhs.unsqueeze(2) * rhs.unsqueeze(1)).flatten(1)
    values = torch.arange(d, device=x.device) + lb
    indices = (
        values[:, None] * values[None, :] - lb
    ).flatten()

    mask = (indices >= 0) & (indices < d)
    # Ensure no probability mass is discarded
    assert torch.all(products[:, ~mask].abs() < 1e-7), \
        "Multiplication would discard non-zero probability mass!"

    result = torch.zeros_like(lhs)
    result.scatter_add_(
        1,
        indices[mask].unsqueeze(0).expand(B, -1),
        products[:, mask]
    )
    return result.unsqueeze(1)

def _bool_op(x, lb, op):
    assert x.ndim == 3 and x.shape[1] == 2
    assert lb <= 0, "Boolean domain must include 0 and 1."

    lhs, rhs = x[:, 0], x[:, 1]
    B, d = lhs.shape

    i0, i1 = -lb, 1 - lb
    assert i1 < d, "Boolean domain exceeds tensor bounds."

    p0, p1 = lhs[:, i0], lhs[:, i1]
    q0, q1 = rhs[:, i0], rhs[:, i1]

    if op == "and":
        r1 = p1 * q1
    elif op == "or":
        r1 = 1 - p0 * q0
    elif op == "->":
        r1 = 1 - p1 * q0
    else:
        raise ValueError(f"Unknown operation: {op}")

    result = torch.zeros_like(lhs)
    result[:, i1] = r1
    result[:, i0] = 1 - r1

    return result.unsqueeze(1)

def _ineq(x, lb, op="<"):
    assert x.ndim == 3 and x.shape[1] == 2
    lhs, rhs = x[:, 0], x[:, 1]
    cumsum = rhs.cumsum(dim=1)
    total = rhs.sum(dim=1, keepdim=True)
    if op == "<":
        p_true = (lhs * (total - cumsum)).sum(dim=1)
    elif op == "<=":
        p_true = (lhs * (total - cumsum + rhs)).sum(dim=1)
    elif op == ">":
        p_true = (lhs * (cumsum - rhs)).sum(dim=1)
    elif op == ">=":
        p_true = (lhs * cumsum).sum(dim=1)
    else:
        raise ValueError(f"Unknown inequality operator: {op}")
    result = torch.zeros_like(lhs)
    result[:, -lb] = 1 - p_true
    result[:, 1 - lb] = p_true
    return result.unsqueeze(1)

def _eq(x, lb):
    assert x.ndim == 3 and x.shape[1] == 2
    lhs, rhs = x[:, 0], x[:, 1]
    p_true = (lhs * rhs).sum(dim=1)

    result = torch.zeros_like(lhs)
    result[:, -lb] = 1 - p_true
    result[:, 1 - lb] = p_true

    return result.unsqueeze(1)


def _noteq(x, lb):
    assert x.ndim == 3 and x.shape[1] == 2
    lhs, rhs = x[:, 0], x[:, 1]
    p_true = 1 - (lhs * rhs).sum(dim=1)

    result = torch.zeros_like(lhs)
    result[:, -lb] = 1 - p_true
    result[:, 1 - lb] = p_true

    return result.unsqueeze(1)


def _sum(x, lb):
    assert len(x.shape) == 3
    num_terms = x.shape[1]

    accumulator = x[:, 0]
    for idx in range(num_terms-1):
        rhs = x[:, idx+1]
        terms = torch.stack([accumulator, rhs], dim=1)
        accumulator = _add(terms, lb)[:, 0]

    return accumulator.unsqueeze(1)


# t-norm family, same convention as the other losses: loss_dim 0 -> min, 1 -> linear (relu), else product
def _tnorm_loss(u, v, loss_dim):
    if loss_dim == 0:
        return torch.min(u, v)
    if loss_dim == 1:
        return torch.relu(u + v - 1)
    return u * v


def _equal_loss(x, loss_dim):
    """x (batch, 2, D). Violation = 1 - P(lhs == rhs)."""
    return (1 - _tnorm_loss(x[:, 0, :], x[:, 1, :], loss_dim).sum(-1)).sum()

# def _equal_loss(x, loss_dim):
#     """x (batch, 2, embed_size). Violation = 1 - P(x_lhs == x_rhs)."""
#     agreement = _tnorm(x[:, 0, :], x[:, 1, :], loss_dim).sum(-1)
#     return (1 - agreement).sum()


def _implication_loss(p_lhs_true, p_rhs_false, loss_dim):
    """a -> b is violated when a is true and b is false."""
    return _tnorm_loss(p_lhs_true, p_rhs_false, loss_dim).sum()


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
    

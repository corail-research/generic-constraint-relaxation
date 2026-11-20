import torch
from torch import nn
import torch.nn.functional as F

from cpmpy.expressions.globalfunctions import Multiplication
from cpmpy.expressions.variables import _NumVarImpl, NegBoolView
from cpmpy.expressions.globalconstraints import GlobalConstraint
from cpmpy.transformations.cse import CSEMap
from cpmpy.expressions.core import Comparison, Operator, Expression

from ..instance import CPM_instance

SUPPORTED_CONSTRAINTS_LOSS = {"alldifferent", "!=", "gcc", "<", "<=", ">", ">="}
PARALLELIZABLE_CONSTRAINTS_ADJ = {"!=", "<", "<=", ">", ">="}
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

    if loss_dim == 1:
        linear_err = torch.relu(x_lhs + x_rhs - 1)
        loss = torch.sum(linear_err)
    else:
        dot_products = torch.linalg.vecdot(x_lhs, x_rhs, dim=-1)
        # loss = mse_loss(dot_products, torch.zeros_like(dot_products))
        loss = torch.sum(dot_products)
    
    return loss

def _notequal_loss_parall(x, adj_matrix, loss_dim):
    """
        x (batch_size, seq_len, embed_size),
        adj_matrix (batch_size, seq_len, seq_len),
    """
    # TODO: check if should be MSE, or if at least give option?
    # mse_loss = nn.MSELoss()
    assert len(x.shape) == 3

    if loss_dim == 1:
        # Compute sum between all node pairs, then apply notequal's linear loss formula
        pairwise_sums = x.unsqueeze(2) + x.unsqueeze(1)
        pairwise_err = torch.relu(pairwise_sums - 1)
        pairwise_err = pairwise_err.sum(dim=-1)

        loss = torch.sum(pairwise_err * adj_matrix)

    elif loss_dim == 2:
        # Compute dot product between all node pairs
        dot_products = torch.bmm(x, x.transpose(1, 2))  # (batch, vertex_count, vertex_count)
        approx_violated_constraints = dot_products * adj_matrix
        # Mask the dot products with the adjacency matrix
        loss = torch.sum(approx_violated_constraints)  # Only keep values for edges

        # targets = torch.zeros_like(dot_products)
        # loss = mse_loss(approx_violated_constraints, targets)

    else: # loss_dim == 0:
        # Compute sum between all node pairs, then apply notequal's linear loss formula
        pairwise_mins = torch.min(x.unsqueeze(2), x.unsqueeze(1))
        pairwise_err = pairwise_mins.sum(dim=-1)

        loss = torch.sum(pairwise_err * adj_matrix)

    return loss


def _alldifferent_loss(x, loss_dim):
    """
    batch loss should take in tensor of size (n, seq_len, embed_size)
    and assume that each item in seq_len is all different
    """
    mse_loss = nn.MSELoss()
    # TODO: this loss function assumes seq_len==embed_size, should implement the other
    x_sum_seq = x.sum(dim=1) # TODO: check size of x_sum_seq, should be batch*subseq=size of a line/block*embed
    target = torch.ones_like(x_sum_seq)  # we want each number in x_sum_eq to be one
    # TODO: is the fact that the same mse_loss object is used problematic for backprop? if we run many different alldifferent_loss() for each sudoku example and backprop at the end?
    loss = mse_loss(x_sum_seq, target)

    return loss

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

def _inequality_loss_parall(x, adj_matrix, inequality_mask):
    """
        x (batch_size, seq_len, embed_size),
        adj_matrix (batch_size, seq_len, seq_len),
    """
    batch_size, seq_len, embed_size = x.shape

    ext_products = torch.einsum("bsi,btj->bstij", x, x)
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

# Computes the generic loss of all non-parallelizable constraints, sequentially
def calculate_sequential_loss(predictions, instance: CPM_instance, loss_dim: int):
    """
    output has size (batch_size, seq_len, embed_size)
    """
    constraints, var_list = instance.decomposed_cons, instance.aug_var_list
    batch_size, n_vars, embed_size = predictions.size()
    loss = torch.tensor(0.0).to(predictions.device)
    # TODO: some constraints could be brought to parallel, using instance mask filter object
    for cons in constraints:
        if cons.name in PARALLELIZABLE_CONSTRAINTS_ADJ:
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
                v_idx = v - instance.domain_lb
                expanded_occurences[v_idx] = occ[i]
                ignore_inds[v_idx] = False                
            
            loss += _cardinality_loss(constrained_subset, expanded_occurences, ignore_inds)

        elif isinstance(cons, Comparison) and isinstance(args_synthetic_vars[0], _NumVarImpl) \
            and (isinstance(args_synthetic_vars[1], _NumVarImpl)) and cons.name == '!=':
            mask = get_constraint_variables_mask(predictions, args_synthetic_vars, var_list)
            constrained_subset = torch.masked_select(predictions, mask).reshape(batch_size, -1, embed_size)
            loss += _notequal_loss(constrained_subset, loss_dim)
        elif isinstance(cons, Comparison) and isinstance(args_synthetic_vars[0], _NumVarImpl) \
            and (isinstance(args_synthetic_vars[1], _NumVarImpl)) and cons.name == '==':
            mask = get_constraint_variables_mask(predictions, args_synthetic_vars, var_list)
            constrained_subset = torch.masked_select(predictions, mask).reshape(batch_size, -1, embed_size)
            loss += _equal_loss(constrained_subset, loss_dim)
        elif isinstance(cons, Comparison) and isinstance(args_synthetic_vars[0], _NumVarImpl) \
            and (isinstance(args_synthetic_vars[1], int)) and cons.name == '==':
            # NOTE: Instance object is filtering out this constraint from its constraint list, so this if statement might not be necessary.
            # TODO: change when there is a cleaner way to determine assignements from constraints
            raise Exception("Equality-to-constant constraint was not removed.")
        elif isinstance(cons, Comparison) and isinstance(args_synthetic_vars[0], _NumVarImpl) \
            and (isinstance(args_synthetic_vars[1], _NumVarImpl)) and (cons.name in ('<=', '<', '>', '>=')):
            mask = get_constraint_variables_mask(predictions, args_synthetic_vars, var_list)
            constrained_subset = torch.masked_select(predictions, mask).reshape(batch_size, -1, embed_size)

            ineq_mask = get_inequality_loss_mask(cons.name, embed_size, predictions.device)
            loss += _inequality_loss(constrained_subset, ineq_mask)
        else:
            raise Exception(f"Constraint {cons} is unknown (type: {type(cons)}; name: {cons.name})")

    return loss

def calculate_parallel_loss(predictions, instances: list[CPM_instance], loss_dim: int):
    cons_types = extract_constraint_names(instances)
    loss = torch.tensor(0.0).to(predictions.device)
    assert len(predictions.shape) == 4
    batch_size, augment_factor, seq_len, emb_dim = predictions.shape
    
    for cons_type in (cons_types & PARALLELIZABLE_CONSTRAINTS_ADJ):
        adj_matrix = torch.stack([instance.adj_matrices[cons_type] for instance in instances])
        adj_matrix = adj_matrix.to(predictions.device)
        batched_adj_matrix = adj_matrix.unsqueeze(1).repeat(1, augment_factor, 1, 1).view(-1, seq_len, seq_len)
        if cons_type == "!=": # or == ""...
            loss += _notequal_loss_parall(predictions.view(-1, seq_len, emb_dim), batched_adj_matrix, loss_dim)
        if cons_type in ('<=', '<', '>', '>='):
            ineq_mask = get_inequality_loss_mask(cons_type, emb_dim, predictions.device)
            loss += _inequality_loss_parall(predictions.view(-1, seq_len, emb_dim), batched_adj_matrix, ineq_mask)
        if cons_type in ('=='):
            loss += _equal_loss(predictions.view(-1, seq_len, emb_dim), batched_adj_matrix)
        # if cons_types == "alldifferent":
    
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
    (1) Computes every synthetic variable of instance.aux_vars_dag, level by level, and appends it to the predictions.
    predictions: (batch, max_var_count, merged_domain_size), one probability vector per base variable.
    Returns (augmented, index, g_lb):
        augmented: (batch, max_var_count + n_aux, D_aug), base rows first, then synthetic rows in DAG order.
                   D_aug = g_ub - g_lb + 1 >= merged_domain_size: the common range grows to fit the synthetic
                   domains, and the base rows are zero-padded to it (merged value v sits in column v - g_lb).
        index:     var -> row of `augmented`
        g_lb:      value of column 0 of `augmented`
    """
    batch_size, n_base_vars, emb = predictions.shape
    merged_lb, dag, cse_map = instance.merged_domain_min, instance.aux_vars_dag, instance.cse_map

    # aux_vars = [v._bv if isinstance(v, NegBoolView) else v for level in dag for v, _ in level]
            # CHECK: all vars should already be in positive view here ^
    aux_vars = [v for level in dag for v, _ in level]
    aug_lb = instance.aug_domain_lb
    aug_ub = instance.aug_domain_ub
    aug_predictions = F.pad(predictions, (merged_lb - aug_lb, aug_ub - (merged_lb + emb - 1)))
    aug_predictions = torch.cat(
        [aug_predictions]
        + [torch.zeros(batch_size, len(aux_vars), aug_predictions.shape[-1])]
        + [torch.eye(aug_ub - aug_lb + 1).unsqueeze(0).repeat(batch_size, 1, 1)]
        , dim=1)

    
    for level in dag:
        # TODO: this could be parallelized, per level
        for var, expr in level:
            # TODO if we want sanity check / validation, check that level has no repeated vars/exprs, or that same v_idx not found twice.
            v_idx = instance.get_expr_var_idx(var)
            aug_predictions[:, (v_idx,)] = _build_primitive(aug_predictions, expr, instance)

        # TODO: check that len ends up at n_base_vars + len(aux_vars)

    return aug_predictions

def _build_primitive(predictions: torch.Tensor, expr, instance: CPM_instance):
    var_indices = instance.aug_var_indices
    cse_map = instance.cse_map
    aug_lb = instance.aug_domain_lb

    arg_vars = []
    vars_idx = []
    for arg in expr.args:
        if isinstance(arg, (list, tuple)) and len(arg)==1:
            arg = arg[0]

        var = None
        if isinstance(arg, (int, bool)):
            var = arg
            idx = instance.aug_max_var_count + (var - aug_lb)
        elif isinstance(arg, (_NumVarImpl)):
            var = arg
            idx = var_indices[var._bv] if isinstance(var, NegBoolView) else var_indices[var]
        elif isinstance(arg, (Expression)):
            var = cse_map.get(arg)  # if cse_map.get(arg) is not None else cse_map.get_decomposition(arg)
            idx = var_indices[var._bv] if isinstance(var, NegBoolView) else var_indices[var]

        assert var is not None, f"Error, argument inside primitive builder is None or unknown to cse_map. Expr: {arg}"
        arg_vars.append(var)
        vars_idx.append(idx)

    neg_bool_mask = torch.tensor([isinstance(var, NegBoolView) for var in arg_vars]).to(torch.bool)

    var = None
    if len(expr.args) == 1:
        var = arg_vars[0]
        arg_row = predictions[:, vars_idx[0]] #.reshape(batch_size, -1, embed_size)
        if isinstance(expr, Operator) and expr.name == '-':
            return _neg(arg_row, var, aug_lb)
    elif len(expr.args) == 2:
        arg_rows = torch.index_select(predictions, dim=1, index=torch.tensor(vars_idx)) #.reshape(batch_size, -1, embed_size)
        arg_rows[:, neg_bool_mask, -aug_lb:-aug_lb+2] = 1 - arg_rows[:, neg_bool_mask, -aug_lb:-aug_lb+2]
        # Sanity check here: confirm that each row in arg_rows has proper sum=1, and if bool has only 0 and 1 spots with non zero
    
        if isinstance(expr, Operator) and expr.name == 'sum':
            return _add(arg_rows, aug_lb)
        if isinstance(expr, Operator) and expr.name == 'wsum' and len(expr.args[0]) == 1:
            return _mul(arg_rows, aug_lb)
        elif isinstance(expr, Operator) and expr.name == 'sub':
            return _sub(arg_rows, aug_lb)
        elif isinstance(expr, Multiplication) and expr.name == 'mul':
            return _mul(arg_rows, aug_lb)
        elif isinstance(expr, Operator) and expr.name == 'and':
            return _bool_op(arg_rows, aug_lb, "and")
        elif isinstance(expr, Operator) and expr.name == 'or':
            return _bool_op(arg_rows, aug_lb, "or")
        elif isinstance(expr, Operator) and expr.name == '->':
            return _bool_op(arg_rows, aug_lb, "->")
        elif isinstance(expr, Comparison) and expr.name in {'<=', '<', '>=', '>'}:
            return _ineq(arg_rows, aug_lb, op=expr.name)
        elif isinstance(expr, Comparison) and expr.name == '==':
            return _noteq(arg_rows, aug_lb)
        elif isinstance(expr, Comparison) and expr.name == '!=':
            return _eq(arg_rows, aug_lb)

    elif len(expr.args) > 2:
        arg_rows = torch.index_select(predictions, dim=1, index=torch.tensor(vars_idx)) #.reshape(batch_size, -1, embed_size)
        arg_rows[:, neg_bool_mask] = 1 - arg_rows[:, neg_bool_mask]
        if isinstance(expr, Operator) and expr.name == 'sum':
            return _sum(arg_rows, aug_lb)

    raise Exception(f"No known decomposition found synthetic var building. Expression: {expr}")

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
        accumulator = _add(terms, lb)[0]

    return accumulator.unsqueeze(0)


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

def get_constraint_variables_mask(x_batched: torch.Tensor, cons_args: list, var_list: list):
    # TODO: NOW replace this mask computation with instance.mask_matrices or whtvr
    mask = torch.zeros_like(x_batched).to(torch.bool)
    # indexes = []
    for var in cons_args:
        # TEMP: TODO: should be completely changed once the proper system of vars/constants/builder cons/... is built
        if not isinstance(var, _NumVarImpl):
            continue
        idx  = var_list.index(var)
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
    

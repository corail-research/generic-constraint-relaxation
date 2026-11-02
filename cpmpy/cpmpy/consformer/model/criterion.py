import torch
from torch import nn

from cpmpy.expressions.variables import _NumVarImpl
from cpmpy.expressions.globalconstraints import GlobalConstraint
from cpmpy.expressions.core import Comparison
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
    constraints, var_list = instance.constraints, instance.var_list
    batch_size, n_vars, embed_size = predictions.size()
    loss = torch.tensor(0.0).to(predictions.device)
    # TODO: some constraints could be brought to parallel, using instance mask filter object
    for cons in constraints:
        if cons.name in PARALLELIZABLE_CONSTRAINTS_ADJ:
            continue

        # TODO: (more long term) will have to think of optimizations, because every single iteration will have a for loop over all constraints
        # example, if all my constraints were linear combinations of vars (or at most of products of vars),
        # then could build a constant matrix of coefs that can just be applied to all variables to compute loss quickly, for whole batch

        if isinstance(cons, GlobalConstraint) and cons.name == 'alldifferent':
            mask = get_constraint_variables_mask(predictions, cons.args, var_list)
            # TODO: rm masked select to use instance.mask_matrices.
            constrained_subset = torch.masked_select(predictions, mask).reshape(batch_size, -1, embed_size)

            # ...
            loss += _alldifferent_loss(constrained_subset, loss_dim)
            # loss += _alldifferent_loss_heterogenous(constrained_subset)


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

        elif isinstance(cons, Comparison) and isinstance(cons.args[0], _NumVarImpl) \
            and (isinstance(cons.args[1], _NumVarImpl)) and cons.name == '!=':
            mask = get_constraint_variables_mask(predictions, cons.args, var_list)
            constrained_subset = torch.masked_select(predictions, mask).reshape(batch_size, -1, embed_size)
            loss += _notequal_loss(constrained_subset, loss_dim)
        elif isinstance(cons, Comparison) and isinstance(cons.args[0], _NumVarImpl) \
            and (isinstance(cons.args[1], int)) and cons.name == '==':
            # NOTE: Instance object is filtering out this constraint from its constraint list, so this if statement might not be necessary.
            # TODO: change when there is a cleaner way to determine assignements from constraints
            pass
        elif isinstance(cons, Comparison) and isinstance(cons.args[0], _NumVarImpl) \
            and (isinstance(cons.args[1], _NumVarImpl)) and (cons.name in ('<=', '<', '>', '>=')):
            mask = get_constraint_variables_mask(predictions, cons.args, var_list)
            constrained_subset = torch.masked_select(predictions, mask).reshape(batch_size, -1, embed_size)

            ineq_mask = get_inequality_loss_mask(cons.name, embed_size, predictions.device)
            loss += _inequality_loss(constrained_subset, ineq_mask)
        else:
            raise Exception(f"Constraint of name {cons.name} is unknown")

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
        # if cons_types == "alldifferent":
    
    return loss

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
    

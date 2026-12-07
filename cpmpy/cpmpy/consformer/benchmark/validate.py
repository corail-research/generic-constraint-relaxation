"""
Part A: is each problem supported (decomposition, initialization), and is its loss right?
The truth is always cpmpy's evaluation of the original constraints, never of the decomposed ones.

Groups of predictions on which the losses and the partial accuracy are computed:
    sol         solutions of ortools                                      one-hot, expected loss = 0 and pacc = 1
    near        a solution with one variable changed, not a solution      one-hot, expected loss > 0 and pacc < 1
    prims only  satisfies the primitives, but not the global              one-hot, expected loss > 0 and pacc < 1
    non-sol     random assignment, not a solution                         one-hot, expected loss > 0 and pacc < 1
    soft sol    softened solutions (see soften)                           fractional, no expectation
    random      random softmax                                            fractional, no expectation
"""

import contextlib
import io
import math
import random
import warnings
from unittest.mock import patch

import torch
import torch.nn.functional as F
from natsort import natsorted

from cpmpy import Model
from cpmpy.consformer import instance as instance_module
from cpmpy.consformer.benchmark import constants as cst
from cpmpy.consformer.benchmark.cases import DECOMPOSED, PROBLEMS
from cpmpy.consformer.instance import CPM_instance, UNDECOMPOSED_GLOBALS
from cpmpy.consformer.model import criterion
from cpmpy.consformer.model.criterion import (GLOBAL_LOSSES, SOLVED_VIOLATION_TOL, build_augmented_predictions,
                                              build_augmented_predictions_batched, calculate_parallel_loss,
                                              calculate_sequential_loss, loss_check_misses_solutions)
from cpmpy.transformations.get_variables import get_variables
from cpmpy.transformations.normalize import toplevel_list

GROUPS = ["sol", "near", "prims only", "non-sol", "soft sol", "random"]
NON_SOLUTIONS = ["near", "prims only", "non-sol"]
FRACTIONAL_EXAMPLES = ["sol", "prims only"]  # groups whose first assignment is softened (see fractional_example)


# -------------------------------------------------------------------------------------------- problems, solutions, instances

def get_vars(constraints):
    """Variables in the order of CPM_instance: an assignment is a list of values in this order."""
    return natsorted(get_variables(constraints), key=lambda v: v.name)


def satisfied(constraints, variables, values):
    for var, value in zip(variables, values):
        var._value = int(value)
    return all(bool(c.value()) for c in toplevel_list(constraints))


def for_ortools(glob, prims):
    """Constraints given to ortools. These globals are decomposed first: cpmpy fails to do it completely (NotImplementedError)."""
    if glob.name in ("gcc", "lex_chain_less", "lex_chain_lesseq"):
        decomposed, defining = glob.decompose()
        return [*decomposed, *defining, *prims]
    return [glob, *prims]


def solve_all(constraints, variables, rng):
    """(uniform sample of at most MAX_SOLUTIONS solutions, number of solutions)"""
    solutions, n_seen = [], 0

    def keep():  # reservoir sampling, as ortools enumerates similar solutions one after the other
        nonlocal n_seen
        n_seen += 1
        position = len(solutions) if len(solutions) < cst.MAX_SOLUTIONS else rng.randrange(n_seen)
        if position < cst.MAX_SOLUTIONS:
            solutions[position:position + 1] = [[int(v.value()) for v in variables]]

    Model(constraints).solveAll(solver="ortools", display=keep, solution_limit=cst.MAX_COUNT, time_limit=cst.COUNT_TIME_LIMIT)
    return solutions, n_seen


def kept_globals(name):
    """Context in which the globals kept whole are those of the problem."""
    return patch.object(instance_module, "UNDECOMPOSED_GLOBALS", frozenset() if name in DECOMPOSED else UNDECOMPOSED_GLOBALS)


def build_instance(name, constraints):
    with kept_globals(name):
        instance = CPM_instance(constraints)
        instance.decompose_model(instance.base_cpm_expr)
        instance.initialize_base_model(instance.domain_lb, instance.domain_size, instance.var_count)
        return instance.initialize_augmented_model(instance.aug_domain_lb, instance.aug_domain_size, instance.aug_var_count)


# ----------------------------------------------------------------------------------------------------- groups of predictions

def one_hot(assignments, instance):
    """On the device of the instance's tensors (instance.device: the gpu if available), like every prediction group."""
    values = torch.tensor(assignments, device=instance_module.device)
    return F.one_hot(values - instance.merged_domain_min, instance.merged_domain_size).double()


def soften(one_hot_preds, instance):
    domain_mask = instance.get_domain_onehot_masks().double()  # 0 in the domain of each variable, -inf outside
    return cst.CONFIDENCE * one_hot_preds + (1 - cst.CONFIDENCE) * torch.softmax(domain_mask, dim=-1)


def build_groups(constraints, variables, instance, solutions, prim_solutions, rng):
    """{group: predictions (A, n_vars, D)}, without the groups that are empty."""
    sol = rng.sample(solutions, min(cst.N_PER_GROUP, len(solutions)))
    prims_only = [s for s in rng.sample(prim_solutions, len(prim_solutions)) if not satisfied(constraints, variables, s)]
    near, non_sol = [], []
    for _ in range(50 * cst.N_PER_GROUP):
        if solutions and len(near) < cst.N_PER_GROUP:
            values, k = list(rng.choice(solutions)), rng.randrange(len(variables))
            values[k] = rng.randint(variables[k].lb, variables[k].ub)
            if not satisfied(constraints, variables, values):
                near.append(values)
        if len(non_sol) < cst.N_PER_GROUP:
            values = [rng.randint(v.lb, v.ub) for v in variables]
            if not satisfied(constraints, variables, values):
                non_sol.append(values)

    assignments = {"sol": sol, "near": near, "prims only": prims_only[:cst.N_PER_GROUP], "non-sol": non_sol}
    groups = {group: one_hot(a, instance) for group, a in assignments.items() if a}
    if sol:
        groups["soft sol"] = soften(groups["sol"], instance)
    domain_mask = instance.get_domain_onehot_masks().double()
    noise = torch.randn(cst.N_PER_GROUP, *domain_mask.shape, dtype=torch.float64, device=domain_mask.device)
    groups["random"] = torch.softmax(3 * noise + domain_mask, dim=-1)
    return groups


# ----------------------------------------------------------------------------------------- losses and accuracy of predictions

def parallel_losses(preds, instance, loss_dim):
    """Loss of every prediction (A,), computed as by the trainer."""
    X, P = build_augmented_predictions_batched(preds.unsqueeze(0), [instance], loss_dim, cst.NESTED)
    losses = calculate_parallel_loss((X, P), [instance], loss_dim, per_instance=True)[:, 0]
    for name, g in instance.global_cons.items():
        losses = losses + GLOBAL_LOSSES[name](X, g, loss_dim).sum(-1)
    return losses


def sequential_losses(preds, instance, loss_dim):
    """Same, by the sequential reference: one constraint and one prediction at a time."""
    X, P = build_augmented_predictions(preds, instance, loss_dim, cst.NESTED)
    with patch.object(criterion, "PARALLELIZABLE_CONSTRAINTS_ADJ", set()):
        return torch.stack([calculate_sequential_loss(X[a:a + 1], instance, loss_dim, bool_probs=P[a:a + 1]) for a in range(len(X))])


def partial_accuracies(preds, instance):
    """Partial accuracy of the argmax of every prediction (A,)."""
    paccs = []
    for pred in preds:
        instance.set_variables_onehot(pred, ignore_var_inds=True)
        paccs.append(instance.get_partial_accuracy())
    return torch.tensor(paccs, dtype=torch.float64)


def fractional_example(one_hot_pred, instance, prims_instance):
    """
    Losses of one softened assignment: {"values", "total": {loss_dim: loss}, "global": {loss_dim: loss}}. The loss is a sum over
    the constraints, so the one of the global alone is the total minus the one of the primitives.
    """
    pred = soften(one_hot_pred, instance).unsqueeze(0)
    total = {ld: parallel_losses(pred, instance, ld).item() for ld in cst.LOSS_DIMS}
    prims = {ld: parallel_losses(pred, prims_instance, ld).item() for ld in cst.LOSS_DIMS}
    values = (instance.merged_domain_min + one_hot_pred.argmax(-1)).tolist()
    return {"values": values, "total": total, "global": {ld: total[ld] - prims[ld] for ld in cst.LOSS_DIMS}}


def stats(values):
    return {"min": values.min().item(), "mean": values.mean().item(), "max": values.max().item()}


def loss_is_wrong(group, loss):
    """Whether the loss of at least one prediction of the group is not as expected."""
    if group == "sol":
        return loss["max"] > SOLVED_VIOLATION_TOL
    return group in NON_SOLUTIONS and loss["min"] <= SOLVED_VIOLATION_TOL


def pacc_is_wrong(group, pacc):
    if group == "sol":
        return pacc["min"] < 1
    return group in NON_SOLUTIONS and pacc["max"] >= 1


# ------------------------------------------------------------------------------------------------- validation of one problem

def error_category(error):
    for text, label in [("un-definable", "free auxiliary variable"), ("No known decomposition", "unsupported expression"),
                        ("is None or unknown to cse_map", "unsupported expression"), ("augmented domain", "constant out of domain"),
                        ("Unsupported constraint", "unsupported constraint"), ("no dedicated relaxation", "unsupported constraint")]:
        if text in str(error):
            return label
    return "crash"


def validate(name):
    """Validates a problem. Returns (results, solutions), the results being saved as json and shown by tables.py."""
    res = {"case": name, "supported": False, "problems": [], "pacc": {}, "loss": {}, "seq_diff": {}, "fractional": {}}
    output = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(output), torch.no_grad():
        warnings.simplefilter("always")
        solutions = run_checks(name, res)
    printed = [line for line in output.getvalue().splitlines() if "WARNING" in line]
    for message in sorted({str(w.message) for w in caught} | set(printed)):
        add_problem(res, "warning", "python", message)
    check_expectations(res)
    return res, solutions


def add_problem(res, category, step, message):
    res["problems"].append({"category": category, "step": step, "message": " ".join(message.split())[:200]})


def add_error(res, step, error):
    add_problem(res, error_category(error), step, f"{type(error).__name__}: {error}")


def run_checks(name, res):
    """Fills res step by step: an error is added to its problems, and the next steps run if they can. Returns the solutions."""
    rng = random.Random(cst.SEED)
    torch.manual_seed(cst.SEED)
    solutions, prim_solutions = [], []

    try:
        glob, prims = PROBLEMS[name]()
        constraints = [glob, *prims]
        variables = get_vars(constraints)
        assert len(get_vars(prims)) == len(variables), "every variable must be in a primitive (see cases.py)"
        res["n_vars"], res["domain"] = len(variables), max(v.ub - v.lb + 1 for v in variables)
    except Exception as e:
        add_error(res, "model", e)
        return solutions

    try:
        solutions, n = solve_all(for_ortools(glob, prims), variables, rng)
        prim_solutions, n_prims = solve_all(prims, variables, rng)
        res["n_solutions"], res["n_prim_solutions"] = n, n_prims
        res["density"] = n / math.prod(v.ub - v.lb + 1 for v in variables)
        res["share"] = n / max(n_prims, 1)
        assert all(satisfied(constraints, variables, s) for s in solutions[:200]), "wrong solutions, for cpmpy's evaluation"
    except Exception as e:
        add_error(res, "ortools", e)

    try:
        instance = build_instance(name, constraints)
        res["n_aux"] = len(instance.aux_var_list)
        res["loss_known_wrong"] = loss_check_misses_solutions(instance)
        groups = build_groups(constraints, variables, instance, solutions, prim_solutions, rng)
    except Exception as e:
        add_error(res, "decomposition", e)
        return solutions

    for ld in cst.LOSS_DIMS:
        try:
            losses = {group: parallel_losses(preds, instance, ld) for group, preds in groups.items()}
            res["loss"][ld] = {group: stats(l) for group, l in losses.items()}
        except Exception as e:
            add_error(res, f"parallel loss ld{ld}", e)
            continue
        try:
            res["seq_diff"][ld] = max((losses[group][:cst.N_SEQUENTIAL] - sequential_losses(preds[:cst.N_SEQUENTIAL], instance, ld))
                                      .abs().max().item() for group, preds in groups.items())
        except Exception as e:
            add_error(res, f"sequential loss ld{ld}", e)

    for group, preds in groups.items():
        try:
            res["pacc"][group] = stats(partial_accuracies(preds, instance))
        except Exception as e:
            add_error(res, f"accuracy {group}", e)

    try:
        prims_instance = build_instance(name, prims)
        for group in FRACTIONAL_EXAMPLES:
            if group in groups:
                res["fractional"][group] = fractional_example(groups[group][0], instance, prims_instance)
    except Exception as e:
        add_error(res, "fractional example", e)

    res["supported"] = len(res["loss"]) == len(cst.LOSS_DIMS)
    return solutions


def check_expectations(res):
    """Adds to the problems the values that are not as expected (see the groups, at the top of the file)."""
    for ld, loss in res["loss"].items():
        for group in GROUPS:
            if group in loss and loss_is_wrong(group, loss[group]):
                known = "" if group != "sol" else " (known limitation)" if res["loss_known_wrong"] else " (UNEXPLAINED)"
                add_problem(res, f"loss {'> 0' if group == 'sol' else '= 0'} on {group}{known}", f"ld{ld}",
                            f"from {loss[group]['min']:.4g} to {loss[group]['max']:.4g}")
        if res["seq_diff"].get(ld, 0) > cst.SEQ_TOL:
            add_problem(res, "sequential != parallel", f"ld{ld}", f"difference up to {res['seq_diff'][ld]:.2g}")
    for group, pacc in res["pacc"].items():
        if pacc_is_wrong(group, pacc):
            add_problem(res, f"pacc {'< 1' if group == 'sol' else '= 1'} on {group}", "pacc", f"from {pacc['min']:.4g} to {pacc['max']:.4g}")

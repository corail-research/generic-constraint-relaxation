"""
Part B: can a small ConsFormer learn each problem from its loss? Short trainings, compared with ortools, an untrained network, and
a control network trained on the primitives only (what is solved without learning the global).

An instance is (values, free): a solution and, for each variable, whether it is free. The variables that are not free are
pre-assigned to their value in the solution (hints), the values of the free ones are ignored by the network.
"""

import contextlib
import copy
import io
import random
import time
from unittest.mock import patch

import torch

from cpmpy import Model
from cpmpy.consformer.benchmark import constants as cst
from cpmpy.consformer.benchmark.cases import PROBLEMS
from cpmpy.consformer.benchmark.validate import build_instance, for_ortools, get_vars, kept_globals, satisfied
from cpmpy.consformer.model.consformer import build_consformer, get_hyperparameters
from cpmpy.expressions.core import Comparison
from cpmpy.solvers import consformer as solver_module
from cpmpy.solvers.consformer import CPM_consformer


# --------------------------------------------------------------------------------------------------------------- instances

def hints_of(values, free):
    return tuple((i, v) for i, (v, f) in enumerate(zip(values, free)) if not f)


def make_instances(solutions, n, rng, excluded=()):
    """n instances with N_HINTS hints, different from those of the excluded instances (two solutions can share their hints)."""
    excluded_hints = {hints_of(*instance) for instance in excluded}
    instances = []
    for _ in range(100 * n):
        values = rng.choice(solutions)
        fixed = rng.sample(range(len(values)), cst.N_HINTS)
        free = [i not in fixed for i in range(len(values))]
        if hints_of(values, free) not in excluded_hints:
            instances.append((values, free))
        if len(instances) == n:
            return instances
    raise ValueError(f"only {len(instances)}/{n} instances without the hints of the test set")


# --------------------------------------------------------------------------------------------------------------- networks

def hyperparams(loss_dim):
    return cst.HYPERPARAMS | {"loss_dim": loss_dim, "use_nested_loss_dim": cst.NESTED, "train_proportion": 1.0, "val_proportion": 0.0,
                              "synthetic_dataset_size": cst.N_TRAIN}


def load_network(variables, weights=""):
    """Network with the given weights, or untrained."""
    torch.manual_seed(cst.SEED)
    domain_size = max(v.ub for v in variables) - min(v.lb for v in variables) + 1
    return build_consformer(get_hyperparameters(domain_size, hyperparams(2)), weights).to(CPM_consformer().device).eval()


def train(name, constraints, instances, loss_dim, path):
    """Trains a network on the instances (None: no hints), and returns it with the training time (s). Weights saved in path."""
    data = mask = None
    if instances is not None:
        data, mask = torch.tensor([values for values, _ in instances]), torch.tensor([free for _, free in instances])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cst.SEED)
    start = time.time()
    with kept_globals(name), contextlib.redirect_stdout(io.StringIO()):
        CPM_consformer().train([Model(constraints)], data, None, mask, hyperparams=hyperparams(loss_dim), model_save_path=str(path))
    duration = time.time() - start
    return load_network(get_vars(constraints), f"{path}_final"), duration


# --------------------------------------------------------------------------------------------------------- share of solved

def solved_by_network(network, constraints, cpm_instance, instances):
    """Share of the instances for which the network satisfies the constraints, in MAX_ITERS iterations."""
    batch = []
    for values, free in instances:  # the same decomposed CPM_instance for all, with the hints of each
        with_hints = copy.copy(cpm_instance)
        with_hints.base_var_inds, with_hints.base_preassigned_vals = torch.tensor(free), torch.tensor(values)
        batch.append(with_hints)
    torch.manual_seed(cst.SEED)
    with patch.object(solver_module, "SOLVED_CHECK_BY_LOSS", False), patch.object(solver_module, "BREAK_UPON_SOLVE", True):
        preds, _ = CPM_consformer().model_predict(network, batch, cst.MAX_ITERS)

    variables, n_solved = get_vars(constraints), 0
    for (values, free), pred in zip(instances, preds):
        predicted = cpm_instance.onehot_to_values(pred).tolist()
        assert hints_of(predicted, free) == hints_of(values, free), "the network changed a pre-assigned variable"
        n_solved += satisfied(constraints, variables, predicted)
    return n_solved / len(instances)


def solved_by_ortools(glob, prims, instances):
    variables, n_solved = get_vars([glob, *prims]), 0
    for values, free in instances:
        hints = [Comparison("==", variables[i], v) for i, v in hints_of(values, free)]
        if Model(for_ortools(glob, prims) + hints).solve(solver="ortools", time_limit=cst.ORTOOLS_TIME_LIMIT):
            n_solved += satisfied([glob, *prims], variables, [int(v.value()) for v in variables])
    return n_solved / len(instances)


# ------------------------------------------------------------------------------------------------------------- one problem

def overfit(res, solutions, model_dir):
    """Yields one row of results per protocol and loss_dim. res, solutions: from validate.validate."""
    name = res["case"]
    base = {"case": name, "density": res.get("density"), "share": res.get("share")}
    if not res["supported"] or len(solutions) < 2:
        yield base | {"note": "skipped: " + (f"{len(solutions)} solution(s)" if res["supported"] else "not supported, see part A")}
        return
    if any(p["category"].startswith("loss > 0 on sol") for p in res["problems"]):
        base["note"] = "loss > 0 on solutions, see part A"

    glob, prims = PROBLEMS[name]()
    constraints = [glob, *prims]
    variables = get_vars(constraints)
    cpm_instance, cpm_prims = build_instance(name, constraints), build_instance(name, prims)
    # the control, evaluated on the full problem, keeps the attention graph it was trained on
    cpm_full_for_control = copy.copy(cpm_instance)
    cpm_full_for_control.base_global_adj_matrix = cpm_prims.base_global_adj_matrix

    rng = random.Random(cst.SEED)
    solutions = rng.sample(solutions, len(solutions))
    n_train = min(len(solutions) - 1, max(1, int(cst.TRAIN_SHARE * len(solutions))))

    for protocol in cst.PROTOCOLS:
        row = base | {"protocol": protocol}
        try:
            if protocol == "hint":
                test = make_instances(solutions[n_train:], cst.N_TEST, rng)
                training = make_instances(solutions[:n_train], cst.N_TRAIN, rng, excluded=test)
            else:
                test, training = [(solutions[0], [True] * len(variables))] * cst.N_TEST, None
            row["ortools"] = solved_by_ortools(glob, prims, test if protocol == "hint" else test[:1])  # no hint: the same instance
            row["untrained"] = solved_by_network(load_network(variables), constraints, cpm_instance, test)
        except Exception as e:
            yield row | {"note": f"{type(e).__name__}: {str(e)[:150]}"}
            continue

        for ld in cst.LOSS_DIMS:
            result = row | {"loss_dim": ld}
            path = model_dir / ("".join(c if c.isalnum() else "_" for c in name) + f"_{protocol}_ld{ld}")
            try:
                network, result["train_s"] = train(name, constraints, training, ld, path)
                result["trained"] = solved_by_network(network, constraints, cpm_instance, test)
                if cst.RUN_CONTROL and protocol == "hint":
                    network, _ = train(name, prims, training, ld, path.with_name(path.name + "_control"))
                    result["control"] = solved_by_network(network, constraints, cpm_full_for_control, test)
                    result["control_prims"] = solved_by_network(network, prims, cpm_prims, test)  # low: primitives not learned
            except Exception as e:
                result["note"] = f"{type(e).__name__}: {str(e)[:150]}"
            yield result

"""
Training, evaluation and CP-SAT baseline of a problem, as used by the run scripts (run_*.py, template.py).

    train      trains a network on cpmpy models (and optional data), saves it with its logs
    validate   solves test instances with a trained network, saves the per-instance logs
    solve_cp   solves the test instances with OR-Tools CP-SAT (reference)
"""

from .constants import *
from cpmpy.model import Model
from .solver import CPM_consformer
from cpmpy.transformations.get_variables import get_variables
from cpmpy.expressions.core import Comparison

import torch
import copy
import os
import json
from natsort import natsorted


def set_default_device():
    """As in the experiments: the tensors are created on the GPU when there is one."""
    if torch.cuda.is_available():
        torch.set_default_device('cuda')


def train(cpm_models: Model | list[Model], hyperparams: dict,
          data: torch.Tensor | None = None,
          variable_mask: torch.Tensor | None = None,
          data_labels: torch.Tensor | None = None,
          model_save_path:str="",
          val_models: Model | list[Model] | None = None, val_data: torch.Tensor | None = None,
          val_data_labels: torch.Tensor | None = None, val_variable_mask: torch.Tensor | None = None):
    # Expects arrays of shape (N_batches, N_vars), and values in variable's [ub; lb]
    # Variable mask is positive/1 on variables that would be modified by model, else are constant
    # val_*: optional external validation set (only with train_proportion == 1.0), see CPM_consformer.train
    if isinstance(cpm_models, Model):
        cpm_models = [cpm_models]
    if isinstance(val_models, Model):
        val_models = [val_models]

    consformer_solver = CPM_consformer()
    consformer_solver.train(cpm_models, data, data_labels, variable_mask, hyperparams=hyperparams,
                            model_save_path=model_save_path,
                            val_models=val_models, val_data=val_data, val_data_labels=val_data_labels,
                            val_variable_mask=val_variable_mask)
    
    return consformer_solver


def set_instance(model: Model, data_instance: torch.Tensor, variable_mask: torch.Tensor):
    # Expects array of shape (N_vars), and values in variable's [ub; lb]
    var_list = get_variables(model.constraints) # mb returns ordered list?
    var_list = natsorted(list(var_list), key=lambda v: v.name)
    for i,val in enumerate(data_instance):
        if not variable_mask[i]:
            model.add(Comparison('==', var_list[i], val.item()))

def validate(models: list[Model], hyperparams: dict, test_data: torch.Tensor | None = None, test_variable_mask: torch.Tensor | None = None,
             model_path:str="", max_iters=1, use_best_model: bool=True, batch_size: int = 1,
             test_max_instance_count: int | None = None):
    # test_max_instance_count: only saved in the logs (the caller cut the test set to it)
    test_model_path=model_path+ ("_best" if use_best_model else "_final")
    test_logs = create_empty_logs()
    test_logs["max_iters"].append(max_iters)
    # Effective values, as used by CPM_consformer.solve_batch / model_predict
    loss_based_stop = SOLVED_CHECK_BY_LOSS and BREAK_UPON_SOLVE
    test_batch_size = max(1, batch_size)
    test_logs["loss_based_stop"].append(loss_based_stop)
    test_logs["test_batch_size"].append(test_batch_size)

    if isinstance(models, Model):
        models = [models]

    is_static_model = len(models) == 1
    has_data = (test_data is not None)

    if not is_static_model and has_data and len(models) != len(test_data):
        raise Exception(f"Number of cpmpy Models specified ({len(models)}) does not match length of data given to validation ({len(test_data)}).")

    if has_data and test_variable_mask is None:
        raise Exception(f"Specified a test dataset for validation without variable masks. The validation would not be able to tell which variables are modifiable.")

    test_models = []
    if has_data:
        for idx in range(len(test_data)):
            test_model = copy.deepcopy(models[0]) if is_static_model else models[idx]
            set_instance(test_model, test_data[idx], test_variable_mask[idx])
            test_models.append(test_model)
    else:
        test_models = models

    # batch_size instances at a time (one line printed per instance when it stops), see CPM_consformer.solve_batch
    instance_logs = [{} for _ in test_models]
    solved = CPM_consformer().solve_batch(test_models, hyperparams=hyperparams, model_path=test_model_path, max_iters=max_iters,
                                          batch_size=batch_size, instance_logs=instance_logs)
    is_solved = []
    for has_sol, instance_log in zip(solved, instance_logs):
        test_logs["test_time_instance"].append(instance_log["time_share"])  # its share of the batch's time, see solve_batch
        test_logs["test_time_wall"].append(instance_log["time_wall"])       # from the start of its batch to its stop
        test_logs["instance_solved"].append(has_sol)
        test_logs["n_iters"].append(instance_log["n_iters"])
        test_logs["partial_accuracy"].append(instance_log["partial_accuracy"])
        is_solved.append(1 if has_sol else 0)

    print(is_solved)

    avg_accuracy = sum(is_solved) / len(is_solved) if len(is_solved) > 0 else -1
    avg_iters = sum(test_logs["n_iters"]) / len(test_logs["n_iters"]) if len(test_logs["n_iters"]) > 0 else -1
    save_logs(test_logs | {
            "loss_based_stop": loss_based_stop,
            "test_batch_size": test_batch_size,
            "accuracy":avg_accuracy,
            "avg_iters":avg_iters,
            "max_iters": max_iters,
            "use_best_model": use_best_model,
            "test_max_instance_count": test_max_instance_count
        },
        model_path, f"test_logs_{hyperparams["test_problem_name"]}.json")

    print(f"Instance accuracy: {sum(is_solved) / len(is_solved)}")
    print(f"{sum(is_solved)} / {len(is_solved)} correct")

def solve_cp(models: list[Model], test_data: torch.Tensor | None = None, test_variable_mask: torch.Tensor | None = None):
    if isinstance(models, Model):
        models = [models]

    is_static_model = len(models) == 1
    has_data = (test_data is not None)

    if not is_static_model and has_data and len(models) != len(test_data):
        raise Exception(f"Number of cpmpy Models specified ({len(models)}) does not match length of data given to validation ({len(test_data)}).")

    if has_data and test_variable_mask is None:
        raise Exception(f"Specified a test dataset for validation without variable masks. The validation would not be able to tell which variables are modifiable.")

    test_models = []
    if has_data:
        for idx in range(len(test_data)):
            test_model = copy.deepcopy(models[0]) if is_static_model else models[idx]
            set_instance(test_model, test_data[idx], test_variable_mask[idx])
            test_models.append(test_model)
    else:
        test_models = models

    is_solved = []
    for i,mod in enumerate(test_models):
        print(f"Instance {i+1}/{len(test_models)} - ", end=" ")
        n_sols = mod.solveAll(solver="ortools", time_limit=10)
        print("\t" + f"solved ({n_sols} sol{'s' if n_sols > 1 else ''})" if n_sols else "no solution found.")
        is_solved.append(1 if n_sols else 0)
    print(is_solved)
    print(f"Instance accuracy: {sum(is_solved) / len(is_solved)}")
    print(f"{sum(is_solved)} / {len(is_solved)} correct")

def create_empty_logs():
    logs = {}

    logs["test_time_instance"] = []
    logs["test_time_wall"] = []
    logs["instance_solved"] = []
    logs["max_iters"] = []
    logs["loss_based_stop"] = []
    logs["test_batch_size"] = []
    logs["n_iters"] = []
    logs["partial_accuracy"] = []
    return logs

def save_logs(logs, log_dir, name="logs.json"):
    log_dir = os.path.join(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    with open(os.path.join(log_dir, name), "w") as f:
        json.dump(logs, f, indent=2)

#!/usr/bin/env python
"""
Sudoku problem in CPMpy for Consformer integration
"""

from .sudoku import *
from .gcol import *
from .constants import *
from cpmpy.model import Model
from cpmpy.consformer.gui import SudokuVisualization, GCOLVisualization
from cpmpy.solvers.consformer import CPM_consformer
from cpmpy.transformations.get_variables import get_variables
from cpmpy.expressions.core import Comparison

import torch
import time
import copy
import os
import json
import wandb
from natsort import natsorted

# TODO: cleanup main files, to avoid having 3 different files called consformer.py
# TODO: eventually have a package or somethng that is imported to have Consformer,
#       that could one day be replaced by any other pytorch model
# maybe some logic can move to cpmpy.Model/consformersolver (like the train, solve, and set instance?)

# TODO: have some sort of clear specification/documentation of the name of all hyperparams
#       (because no cli arg to be able to --help)
# HYPERPARAMS = [
#     {"epochs": 400, "ape_dim": 2, "layer_count": lay_c, "train_proportion":tp, "val_proportion":tp, "threshold":s_thresh, "scheduler":sch}
#     # for tp in [0.001, 0.01],
#     for tp in [0.3]
#     for lay_c in [2, 7]
#     # for sch in ["ExponentialLR", "CosineAnnealingLR", ""]
#     for sch in ["ExponentialLR", ""]
#     # for s_thresh in [0.01, 0.05, 0.1, 0.5, 0.7]
#     for s_thresh in [0.05, 0.5]
# ]
HYPERPARAMS = [
    # GRAPH COLORING START
    # {"batch_size":256, "assignment_augment_factor":4, "epochs": 2, "ape_dim": 1, "layer_count": 3, "train_proportion":0.5, "val_proportion":0.2, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
    {"batch_size":512, "assignment_augment_factor":1, "epochs": 5000, "rpe":"mask", "ape_dim": 0, "layer_count": 4, "train_proportion":0.95, "val_proportion":0.05, "threshold":0.7, "scheduler":"", "learning_rate":0.0001},
    # {"batch_size":512, "assignment_augment_factor":1, "epochs": 10, "rpe":"mask", "ape_dim": 0, "layer_count": 2, "train_proportion":0.95, "val_proportion":0.05, "threshold":0.7, "scheduler":"", "learning_rate":0.0001},
]


# Problems and path specifications
# BASE_FOLDER = "./cpmpy/consformer/model/test_saved_generic_models/test_16_16_longer_30_04_2026"
# PROBLEM = "sudoku"
BASE_FOLDER = "./cpmpy/consformer/model/saved_generic_models/results_gcol_08_2026"
PROBLEM = "graph-coloring"


def main(hyperparams, base_folder):
    dir = os.path.join(base_folder)
    os.makedirs(dir, exist_ok=True)
    torch.manual_seed(0xdeadbeef)
    print("=== DEVICE available: ", ("CUDA" if torch.cuda.is_available() else "cpu"))
    visualizer = None
    train_data = None
    test_data = None
    train_data_labels = None
    test_data_labels = None
    train_variable_mask = None
    test_variable_mask = None

    if PROBLEM == "sudoku":
        DIM = 4
        model = build_sudoku_N(DIM)

        if DIM == 3:
            data_range = "39_50" # 47_64 apres
            # data_range = "65_80"
            hyperparams["problem_name"] = f"sudoku_3x3_{data_range}"
            model_path = f"{base_folder}/{get_model_name(hyperparams, hyperparams["problem_name"])}"
            # model_path = "./cpmpy/consformer/model/test_saved_generic_models/to_validate_25_03_2026/generic-consformer_sudoku_3x3_39_50_ape_dim-2_epochs-5000_layer_count-7"
            train_data, train_data_labels, test_data, test_data_labels = load_datasets_torch(
                train_data_path_x = f"../Consformer/data/sudoku/sudoku_{data_range}_train.pt",
                train_data_path_y = f"../Consformer/data/sudoku/labels_{data_range}_train.pt",
                test_data_path_x = f"../Consformer/data/sudoku/sudoku_{data_range}_test.pt",
                test_data_path_y = f"../Consformer/data/sudoku/labels_{data_range}_test.pt",
            )
        elif DIM == 4:
            hyperparams["problem_name"] = "sudoku_4x4"
            model_path = f"{base_folder}/{get_model_name(hyperparams, hyperparams["problem_name"])}"
            
            train_data, train_data_labels, test_data, test_data_labels = load_datasets_csv("./examples/consformer/sudoku4x4/16x16Dataset.csv")
        elif DIM == 5:
            hyperparams["problem_name"] = "sudoku_5x5"
            model_path = f"{base_folder}/{get_model_name(hyperparams, hyperparams["problem_name"])}"
            train_data, train_data_labels, test_data, test_data_labels = \
                load_datasets_csv("./examples/consformer/sudoku5x5/25x25Dataset.csv", has_labels=False)
            pass    
        else:
            raise Exception("Unsupported dimension for sudoku")
        if VISUALIZE_INSTANCE:
            visualizer = SudokuVisualization()
        train_variable_mask = (train_data == 0)
        test_variable_mask = (test_data == 0)
        models = [model]
        test_models = [copy.deepcopy(model)]

    elif PROBLEM == "graph-coloring":
        vertices_count = 50
        test_vertices_count = 50
        colors_count = 5
        graph_adj_mat_train, graph_adj_mat_test = load_adj_mat_torch(
            f"../Consformer/data/graph_coloring/graphcoloring_{vertices_count}_vert_{colors_count}_color_train.pt",
            f"../Consformer/data/graph_coloring/graphcoloring_{test_vertices_count}_vert_{colors_count}_color_test.pt",
        )
        hyperparams["problem_name"] = f"gcol_{vertices_count}_{colors_count}"
        model_path = f"{base_folder}/{get_model_name(hyperparams, hyperparams["problem_name"])}"

        # if VISUALIZE_INSTANCE:
        #     visualizer = GCOLVisualization()

        models = []
        if TRAIN:
            models = build_gcol(graph_adj_mat_train, colors_count)
        if EVAL:
            test_models = build_gcol(graph_adj_mat_test, colors_count)
        
    else:
        raise Exception("Invalid problem chosen.")

    print("=> Model path: ", model_path)

    if TRAIN:
        print(f"=> Loaded {len(train_data if train_data is not None else models)} {'training instances' if train_data is not None else 'train models'}.")# and {len(test_data if test_data is not None else [])} test instances.")
        solver = train(models, hyperparams, train_data, train_variable_mask, 
                    data_labels=train_data_labels, model_save_path=model_path, train_log=TRAIN_LOG)
    if EVAL:
        print(f"=> Loaded {len(test_data if test_data is not None else test_models)} {'test instances' if test_data is not None else 'test models'}.")
        validate(test_models, hyperparams, test_data, test_variable_mask, model_path, TEST_MAX_ITERS, global_log=VALIDATION_LOG,
                 per_instance_log=VALIDATION_PER_INSTANCE_LOG, use_best_model=USE_BEST_MODEL, 
                 visualizer=visualizer, visualize_attention=VISU_ATTN)

    # var_dict = solve(model, test_instance, "ortools")
    # sudoku_pretty_print(var_dict, "puzzle", DIM, test_instance.int() != 0)

def get_model_name(params = {}, problem_name = ""):
    name = "generic-consformer_" + problem_name
    for key in sorted(params):
        if key == "problem_name":
            continue
        name = name + '_' + str(key) + '-' + str(params[key])
    return name

def train(cpm_models: Model | list[Model], hyperparams: dict,
          data: torch.Tensor | None = None, 
        #   test_data: torch.Tensor = torch.tensor([]), 
          variable_mask: torch.Tensor | None = None, 
        #   test_variable_mask: torch.Tensor | None = None,
          data_labels: torch.Tensor | None = None, 
        #   test_data_labels: torch.Tensor | None = None, 
          model_save_path:str="", train_log: bool = False):
    # Expects arrays of shape (N_batches, N_vars), and values in variable's [ub; lb]
    # Variable mask is positive/1 on variables that would be modified by model, else are constant
    if isinstance(cpm_models, Model):
        cpm_models = [cpm_models]

    consformer_solver = CPM_consformer()
    consformer_solver.train(cpm_models, data, data_labels, variable_mask, hyperparams=hyperparams, 
                            model_save_path=model_save_path, train_log=train_log)
    
    return consformer_solver


def set_instance(model: Model, data_instance: torch.Tensor, variable_mask: torch.Tensor):
    # Expects array of shape (N_vars), and values in variable's [ub; lb]
    var_list = get_variables(model.constraints) # mb returns ordered list?
    var_list = natsorted(list(var_list), key=lambda v: v.name)
    for i,val in enumerate(data_instance):
        if not variable_mask[i]:
            model.add(Comparison('==', var_list[i], val.item()))

def validate(models: Model | list[Model], hyperparams: dict, test_data: torch.Tensor | None = None, test_variable_mask: torch.Tensor | None = None,
             model_path:str="", max_iters=1, global_log: bool=False, per_instance_log: bool=False, use_best_model: bool=True, visualizer=None, visualize_attention: bool=False):
    test_model_path=model_path+ ("_best" if use_best_model else "_final")
    test_logs = create_empty_logs()
    test_logs["max_iters"].append(max_iters)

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
            test_model = models[idx % len(models)]
            set_instance(test_model, test_data[idx], test_variable_mask[idx])
            test_models.append(test_model)
    else:
        test_models = models

    acc = []
    for i,mod in enumerate(test_models):
        print(f"Instance {i}/{len(test_models)} - ", end=" ")
        start_time = time.time()
        # TODO: should solve this to pass an actual  list to solveall and use at least prediction parall. no? instead of recalling solve on a list of length 1 for each model/instance
        instance_log = {}
        n_sols, user_vars = mod.solve(solver="consformer", model=mod, model_path=test_model_path, max_iters=max_iters, hyperparams=hyperparams, per_instance_log=per_instance_log, visualizer=visualizer, visualize_attention=visualize_attention, instance_log=instance_log)
        test_logs["test_time_instance"].append(time.time() - start_time)
        test_logs["instance_solved"].append(n_sols)
        test_logs["n_iters"].append(instance_log["n_iters"])
        print(f"\t{'solved' if n_sols else 'timeout'}")
        acc.append(n_sols)
    
    print(acc)

    test_logs["accuracy"].append(sum(acc) / len(acc))
    if global_log:
        wandb_run = create_wandb_run(hyperparams)
        wandb_run.config["max_iters"] = max_iters
        for test_time, instance_solved, n_iters in zip(test_logs["test_time_instance"], test_logs["instance_solved"], test_logs["n_iters"]):
            wandb_run.log({
                "test_time_instance":test_time,
                "instance_solved":instance_solved,
                "n_iters": n_iters,
            })
        wandb_run.log({"accuracy":test_logs["accuracy"][-1]})
    save_logs(test_logs, model_path, "test_logs.json")

    print(f"Instance accuracy: {sum(acc) / len(acc)}")
    print(f"{sum(acc)} / {len(acc)} correct")

def create_empty_logs():
    logs = {}

    logs["test_time_instance"] = []
    logs["instance_solved"] = []
    logs["max_iters"] = []
    logs["n_iters"] = []
    logs["accuracy"] = []
    return logs

def create_wandb_run(hyperparameters):
    wandb_run = wandb.init(
        # Set the wandb entity where your project will be logged (generally your team name).
        entity="sigma-signup-polytechnique",
        # Set the wandb project where this run will be logged.
        project="consformer-dynamic-constraints-wip",
        # Track hyperparameters and run metadata.
        config=hyperparameters,
        reinit=True
    )
    wandb_run.config["architecture"] = "Transformer"

    return wandb_run

def save_logs(logs, log_dir, name="logs.json"):
    log_dir = os.path.join(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    with open(os.path.join(log_dir, name), "w") as f:
        json.dump(logs, f, indent=2)

if __name__ == "__main__":
    if type(HYPERPARAMS) == type([]):
        import gc
        for h in HYPERPARAMS:
            main(h, BASE_FOLDER)
            gc.collect()
            torch.cuda.empty_cache()
    else:
        main(HYPERPARAMS, BASE_FOLDER)
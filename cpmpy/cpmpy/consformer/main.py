#!/usr/bin/env python
"""
Sudoku problem in CPMpy for Consformer integration
"""

from .sudoku import *
from .gcol import *
from .constants import *
from cpmpy.model import Model
from cpmpy.model import SolverInterface
from cpmpy.consformer.gui import SudokuVisualization, GCOLVisualization

import torch
from tqdm import tqdm
import copy
import os
import json
import wandb

# TODO: cleanup main files, to avoid having 3 different files called consformer.py
# TODO: eventually have a package or somethng that is imported to have Consformer,
#       that could one day be replaced by any other pytorch model
# maybe some logic can move to cpmpy.Model/consformersolver (like the train, solve, and set instance?)

# TODO: test end2end training for 3x3, then 4x4 for all the format logic and stuff!
# todo: then integrate actual generic loss function to training!
# todo: then add a simple constraint (ex. notequal?), and


# TODO: have some sort of clear specification/documentation of the name of all hyperparams
#       (because no cli arg to be able to --help)
# hyperparams = {"epochs": 1000}
# HYPERPARAMS = {"epochs": 200, "ape_dim": 2, "layer_count": 3, "train_proportion":0.001, "val_proportion":0.001, "threshold":0.1}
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
# HYPERPARAMS = [
#     {"epochs": ep, "ape_dim": 2, "layer_count": lay_c, "train_proportion":tp, "val_proportion":tp, "threshold":s_thresh, "scheduler":sch, "learning_rate":lr}
#     # for tp in [0.001, 0.01],
#     for (tp, ep) in [(0.01, 100), (0.3, 15)]
#     for lay_c in [2, 7]
#     # for sch in ["ExponentialLR", "CosineAnnealingLR", ""]
#     for sch in ["ExponentialLR", ""]
#     # for s_thresh in [0.01, 0.05, 0.1, 0.5, 0.7]
#     for s_thresh in [0.05, 0.5]
#     for lr in [0.0001, 0.00001]
# ]
HYPERPARAMS = [
    # {"epochs": 20, "ape_dim": 2, "layer_count": 7, "train_proportion":0.3, "val_proportion":0.3, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
    # {"epochs": 30, "ape_dim": 2, "layer_count": 7, "train_proportion":0.3, "val_proportion":0.3, "threshold":0.5, "scheduler":"", "learning_rate":0.00001},
    # {"epochs": 100, "ape_dim": 2, "layer_count": 7, "train_proportion":0.01, "val_proportion":0.01, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
    # last run:
    # {"epochs": 30, "ape_dim": 2, "layer_count": 7, "train_proportion":0.3, "val_proportion":0.3, "threshold":0.9, "scheduler":"", "learning_rate":0.0001},
    # DEBUG 30/04/2026
    # {"epochs": 2000, "ape_dim": 2, "layer_count": 7, "train_proportion":0.4, "val_proportion":0.3, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
    # {"rpe":"learned", "epochs": 5, "ape_dim": 2, "layer_count": 7, "train_proportion":0.4, "val_proportion":0.3, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
    # {"epochs": 8000, "ape_dim": 2, "layer_count": 3, "train_proportion":0.4, "val_proportion":0.3, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
    # {"epochs": 3500, "ape_dim": 2, "layer_count": 4, "train_proportion":0.3, "val_proportion":0.3, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
    # {"epochs": 8000, "ape_dim": 2, "layer_count": 4, "train_proportion":0.3, "val_proportion":0.3, "threshold":0.0, "scheduler":"", "learning_rate":0.0001},
    # {"epochs": 5, "ape_dim": 2, "layer_count": 2, "train_proportion":0.3, "val_proportion":0.3, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
    # GRAPH COLORING START
    {"batch_size":1, "epochs": 10, "ape_dim": 1, "layer_count": 3, "train_proportion":0.0005, "val_proportion":0.002, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
]


# Problems and path specifications
# BASE_FOLDER = "./cpmpy/consformer/model/test_saved_generic_models/test_16_16_longer_30_04_2026"
# PROBLEM = "sudoku"
BASE_FOLDER = "./cpmpy/consformer/model/test_saved_generic_models/test_new_constraints_06_2026"
PROBLEM = "graph-coloring"


def main(hyperparams, base_folder):
    dir = os.path.join(base_folder)
    os.makedirs(dir, exist_ok=True)
    torch.manual_seed(0xdeadbeef)
    print("=== DEVICE available: ", ("CUDA" if torch.cuda.is_available() else "cpu"))
    # model_path = "./cpmpy/consformer/model/saved_models"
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
            # model_path = "./cpmpy/consformer/model/saved_generic_models/easy-sudoku-norpe-0.5-65_80-2dape-addmixer-MSE-gumbel0.1-AdamW-dropout0.1-embed128-3h3l-bs512-lr0.0001"
            data_range = "39_50" # 47_64 apres
            # data_range = "65_80"
            hyperparams["problem_name"] = f"sudoku_3x3_{data_range}"
            model_path = f"{base_folder}/{get_model_name(hyperparams, hyperparams["problem_name"])}"
            # model_path = "./cpmpy/consformer/model/test_saved_generic_models/to_validate_25_03_2026/generic-consformer_sudoku_3x3_39_50_ape_dim-2_epochs-5000_layer_count-7"
            
            # model_path = "./cpmpy/consformer/model/test_saved_generic_models/generic-consformer-test-epochs1-norpe-0.7-2dape-addmixer-MSE-gumbel0.1-AdamW-dropout0.1-embed128-3h7l-bs512-lr0.0001"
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
        colors_count = 5
        graph_adj_mat_train, graph_adj_mat_test = load_adj_mat_torch(
            f"../Consformer/data/graph_coloring/graphcoloring_{vertices_count}_vert_{colors_count}_color_train.pt",
            f"../Consformer/data/graph_coloring/graphcoloring_{vertices_count}_vert_{colors_count}_color_test.pt",
        )
        hyperparams["problem_name"] = f"gcol_{vertices_count}_{colors_count}"
        model_path = f"{base_folder}/{get_model_name(hyperparams, hyperparams["problem_name"])}"

        # if VISUALIZE_INSTANCE:
        #     visualizer = GCOLVisualization()
        # train_data = torch.zeros(graph_adj_mat_train.shape[0], vertices_count, colors_count)
        # test_data = torch.zeros(graph_adj_mat_test.shape[0], vertices_count, colors_count)
        # train_variable_mask = torch.ones_like(train_data)
        # test_variable_mask = torch.ones_like(test_data)
        # train_variable_mask = torch.ones(graph_adj_mat_train.shape[0], vertices_count, colors_count)
        # test_variable_mask = torch.ones(graph_adj_mat_test.shape[0], vertices_count, colors_count)

        models = []
        if TRAIN:
            models = build_gcol(graph_adj_mat_train, colors_count)
        # test_model = build_gcol(graph_adj_mat_test)
        if EVAL:
            test_models = build_gcol(graph_adj_mat_test, colors_count)
        
    else:
        raise Exception("Invalid problem chosen.")

    print("=> Model path: ", model_path)
    print(f"=> Loaded {len(train_data if train_data is not None else models)} {'training instances' if train_data is not None else 'train models'}.")# and {len(test_data if test_data is not None else [])} test instances.")

    if TRAIN:
        solver = train(models, hyperparams, train_data, train_variable_mask, 
                    data_labels=train_data_labels, model_save_path=model_path, train_log=TRAIN_LOG)
    if EVAL:
        validate(test_models, hyperparams, test_data, test_variable_mask, model_path, TEST_MAX_ITERS, global_log=VALIDATION_LOG,
                 per_instance_log=VALIDATION_PER_INSTANCE_LOG, use_best_model=USE_BEST_MODEL, 
                 visualizer=visualizer, visualize_attention=VISU_ATTN)

    # test_instance = train_data[3]
    # # # var_dict = solve(model, test_instance, "ortools")
    # var_dict = solve(model, test_instance, "consformer", model_load_path=test_model_path, max_iters=20)
    # sudoku_pretty_print(var_dict, "puzzle", DIM, test_instance.int() != 0)
    # validate(model, test_data[100:110], model_path, 20)
    # validate(model, hyperparams, test_data[:5], model_path, 40, per_instance_log=False)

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

# TODO: is this function still useful? seems deprecated, if so would have to be retested
# def solve(model: Model, instance, solver: str = "consformer", model_load_path:str="", max_iters: int = 200):
#     model_copy = copy.deepcopy(model)
#     set_instance(model_copy, instance)
#     start_time = time.time()
#     if solver == "consformer":
#         n_sols, user_vars = model_copy.solveAll(solver="consformer", model_path=model_load_path, max_iters=max_iters, hyperparams=HYPERPARAMS)
#     else:
#         n_sols, user_vars = model_copy.solve(solver=solver)
#     print("Time for solving: ", time.time() - start_time)
    
#     var_dict = {v.name: v.value() for v in user_vars}

#     print("n_solutions:", n_sols, "\n")
#     return var_dict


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
    # iters = len(test_data) if is_static_model else len(models)
    for mod in test_models:
        start_time = time.time()
        # TODO: should solve this to pass an actual  list to solveall and use at least prediction parall. no? instead of recalling solve on a list of length 1 for each model/instance
        n_sols, user_vars = mod.solve(solver="consformer", model=mod, model_path=test_model_path, max_iters=max_iters, hyperparams=hyperparams, per_instance_log=per_instance_log, visualizer=visualizer, visualize_attention=visualize_attention)
        test_logs["test_time_instance"].append(time.time() - start_time)
        test_logs["instance_solved"].append(n_sols)
        acc.append(n_sols)
    
    print(acc)

    test_logs["accuracy"].append(sum(acc) / len(acc))
    if global_log:
        wandb_run = create_wandb_run(hyperparams)
        wandb_run.config["max_iters"] = max_iters
        for test_time, instance_solved in zip(test_logs["test_time_instance"], test_logs["instance_solved"]):
            wandb_run.log({
                "test_time_instance":test_time,
                "instance_solved":instance_solved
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
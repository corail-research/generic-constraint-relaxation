#!/usr/bin/env python
"""
Sudoku problem in CPMpy for Consformer integration
"""

from .sudoku import *
from cpmpy.model import Model
from cpmpy.model import SolverInterface
from cpmpy.consformer.gui import SudokuVisualization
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
    {"epochs": 30, "ape_dim": 2, "layer_count": 7, "train_proportion":0.3, "val_proportion":0.3, "threshold":0.0, "scheduler":"", "learning_rate":0.0001},
    {"epochs": 30, "ape_dim": 2, "layer_count": 7, "train_proportion":0.3, "val_proportion":0.3, "threshold":0.5, "scheduler":"ExponentialLR", "learning_rate":0.0001},
    {"epochs": 30, "ape_dim": 2, "layer_count": 2, "train_proportion":0.3, "val_proportion":0.3, "threshold":0.5, "scheduler":"", "learning_rate":0.0001},
]
# HYPERPARAMS = {"epochs": 200, "ape_dim": 2, "layer_count": 3, "train_proportion":0.8, "val_proportion":0.2, "threshold":0.1}

# Training and evaluation runs toggle
TRAIN = False
EVAL = True
USE_BEST_MODEL = False # else use final one saved
VISUALIZE = False
VISU_ATTN = False

# Wandb logging toggles
TRAIN_LOG = True
VALIDATION_LOG = False
VALIDATION_PER_INSTANCE_LOG = False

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

    if PROBLEM == "sudoku":
        DIM = 3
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
            
            train_proportion=hyperparams.get("train_proportion")
            val_proportion=hyperparams.get("val_proportion")
            if train_proportion and val_proportion:
                train_data, train_data_labels, test_data, test_data_labels = \
                    load_datasets_csv("./examples/consformer/sudoku4x4/16x16Dataset.csv", train_proportion, val_proportion)
            else:
                load_datasets_csv("./examples/consformer/sudoku4x4/16x16Dataset.csv")
        elif DIM == 5:
            hyperparams["problem_name"] = "sudoku_5x5"
            model_path = f"{base_folder}/{get_model_name(hyperparams, hyperparams["problem_name"])}"
            train_data, train_data_labels, test_data, test_data_labels = \
                load_datasets_csv("./examples/consformer/sudoku5x5/25x25Dataset.csv", has_labels=False)
            pass    
        else:
            raise Exception("Unsupported dimension for sudoku")
        if VISUALIZE:
            visualizer = SudokuVisualization()
        train_variable_mask = (train_data == 0)
        test_variable_mask = (test_data == 0)

    elif PROBLEM == "graph-coloring":
        pass
        
    else:
        raise Exception("Invalid problem chosen.")

    print("=> Model path: ", model_path)
    print(f"=> Loaded {len(train_data)} training instances and {len(test_data)} test instances.")
    
    if TRAIN:
        solver = train(model, hyperparams, train_data, test_data, train_variable_mask, test_variable_mask, 
                    train_data_labels=train_data_labels, test_data_labels=test_data_labels, model_save_path=model_path, train_log=TRAIN_LOG)
    if EVAL:
        validate(model, hyperparams, test_data[:3], model_path, 10, global_log=VALIDATION_LOG, per_instance_log=VALIDATION_PER_INSTANCE_LOG, use_best_model=USE_BEST_MODEL, visualizer=visualizer, visualize_attention=VISU_ATTN)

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

def train(model: Model, hyperparams: dict,
          train_data: torch.Tensor = torch.tensor([]), test_data: torch.Tensor = torch.tensor([]), 
          train_variable_mask: torch.Tensor | None = None, test_variable_mask: torch.Tensor | None = None,
          train_data_labels: torch.Tensor | None = None, test_data_labels: torch.Tensor | None = None, 
          model_save_path:str="", train_log: bool = False):
    # Expects arrays of shape (N_batches, N_vars), and values in variable's [ub; lb]
    # Variable mask is positive/1 on variables that would be modified by model, else are constant

    consformer_solver = CPM_consformer(model)
    consformer_solver.train(train_data, train_data_labels, test_data, test_data_labels, 
                            train_variable_mask, test_variable_mask, hyperparams=hyperparams, 
                            model_save_path=model_save_path, train_log=train_log)
    
    return consformer_solver


def solve(model: Model, instance, solver: str = "consformer", model_load_path:str="", max_iters: int = 200):
    model_copy = copy.deepcopy(model)
    set_instance(model_copy, instance)
    start_time = time.time()
    if solver == "consformer":
        n_sols, user_vars = model_copy.solveAll(solver="consformer", model_path=model_load_path, max_iters=max_iters, hyperparams=HYPERPARAMS)
    else:
        n_sols, user_vars = model_copy.solve(solver=solver)
    print("Time for solving: ", time.time() - start_time)
    
    var_dict = {v.name: v.value() for v in user_vars}

    print("n_solutions:", n_sols, "\n")
    return var_dict


def set_instance(model: Model, data_instance: torch.Tensor, empty_val=0):
    # Expects array of shape (N_vars), and values in variable's [ub; lb]
    var_list = get_variables(model.constraints) # mb returns ordered list?
    var_list = natsorted(list(var_list), key=lambda v: v.name)
    for i,val in enumerate(data_instance):
        if val != empty_val:
            model.add(Comparison('==', var_list[i], val.item()))

def validate(model: Model, hyperparams: dict, test_data: torch.Tensor = torch.tensor([]), model_path:str="", 
             max_iters=1, global_log: bool=False, per_instance_log: bool=False, use_best_model: bool=True, visualizer=None, visualize_attention: bool=False):
    test_model_path=model_path+ ("_best" if use_best_model else "_final")
    acc = []
    test_logs = create_empty_logs()
    test_logs["max_iters"].append(max_iters)
    for test_instance in tqdm(test_data):
        start_time = time.time()
        model_instance = copy.deepcopy(model)
        set_instance(model_instance, test_instance)
        n_sols, user_vars = model_instance.solveAll(solver="consformer", model_path=test_model_path, max_iters=max_iters, hyperparams=hyperparams, per_instance_log=per_instance_log, visualizer=visualizer, visualize_attention=visualize_attention)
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
    print(f"{sum(acc)} / {len(test_data)} correct")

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
        project="consformer-new-constraints",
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
        for h in HYPERPARAMS:
            main(h, BASE_FOLDER)
    else:
        main(HYPERPARAMS, BASE_FOLDER)
#!/usr/bin/env python
"""
"""

from .constants import *
from cpmpy.consformer.model.consformer import get_model_name
from .examples.other_examples import OTHER_EXAMPLES

import os
import json
import wandb

# Problems and path specifications
BASE_FOLDERS = [
    # "../_results/int_regularizer_tests_10_2026",  # idem.
    "../_results/debug_gcol_10_2026",
]

PROBLEMS = [
    # "sudoku",
    # "sudoku",
    # "sudoku",
    # "sudoku-neq",
    "graph-coloring",
    "graph-coloring",
    "graph-coloring",
    "graph-coloring",
]

HYPERPARAMS = [
    {"loss_dim":0, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    {"loss_dim":1, "quad_regularizer_coef":0.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    {"loss_dim":2, "quad_regularizer_coef":1.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},

    {"loss_dim":0, "quad_regularizer_coef":1.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    {"loss_dim":0, "quad_regularizer_coef":0.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},

    {"loss_dim":2, "quad_regularizer_coef":0.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    {"loss_dim":1, "quad_regularizer_coef":1.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    {"loss_dim":1, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},

    # {"loss_dim":2, "quad_regularizer_coef":1.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    # {"loss_dim":2, "quad_regularizer_coef":0.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    # {"loss_dim":1, "quad_regularizer_coef":1.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    # {"loss_dim":1, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    # # {"loss_dim":0, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    # # {"loss_dim":1, "quad_regularizer_coef":0.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    # # {"loss_dim":0, "quad_regularizer_coef":0.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    # # {"loss_dim":0, "quad_regularizer_coef":1.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 200, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
]


def main(problem, hyperparams, base_folder):
    base_dir = os.path.join(base_folder)
    if not os.path.isdir(base_dir):
        raise Exception(f"Base path '{base_dir}' does not exist.")

    load_problem_name(problem, hyperparams)
    model_path = f"{base_folder}/{get_model_name(hyperparams, hyperparams["problem_name"])}"

    publish_folder(hyperparams, base_dir, model_path)


def load_problem_name(problem, hyperparams):
    DIM = 3
    data_range = "39_50"
    if problem == "sudoku-ood":
        data_range = "47_64"
    if problem == "sudoku16" or problem == "sudoku16-neq":
        DIM = 4

    if (problem == "sudoku" or problem == "sudoku-broken" or problem == "het-sudoku-static" 
        or problem == "het-sudoku" or problem == "het-sudoku-broken" or problem == "het-sudoku-neq"
        or problem == "sudoku-neq" or problem == "sudoku-synthetic" or problem == "sudoku-ood"
        or problem == "sudoku16" or problem == "sudoku16-neq"):
        assert (DIM in (3, 4, 5)), "Unsupported dimension for sudoku"
        precise_problem_name = f"{problem}_{DIM}x{DIM}"
        if not (problem == "sudoku-synthetic"):
            if DIM == 3:
                # data_range = "65_80"
                precise_problem_name = f"{problem}_{DIM}x{DIM}_{data_range}"
            elif DIM == 4:
                pass
            elif DIM == 5:
                pass

    elif problem == "graph-coloring":
        vertices_count = 50
        test_vertices_count = 50
        colors_count = 5
        precise_problem_name = f"gcol_{vertices_count}_{colors_count}"
        
    elif problem == "cardinality-test":
        precise_problem_name = "cardinality_easy"

    elif problem == "cardinality-grid-w-ineq":
        precise_problem_name = f"card_w_ineq"

    elif problem == "cardinality-grid" or problem == "cardinality-grid-16":
        if problem == "cardinality-grid-16":
            precise_problem_name = f"grid_card_16x16"
        else:
            data_range = "39_50"
            # data_range = "65_80"
            precise_problem_name = f"grid_card_{data_range}"

    elif problem == "heterogenous-test" or problem == "heterogenous-test-neq":
        precise_problem_name = problem

    elif problem == "car-sequencing" or problem == "car-sequencing-ood":
        precise_problem_name = "carseq_100_200" if problem == "car-sequencing" else "carseq_200_400"

    elif problem == "social-golfers":
        # precise_problem_name = f"sgolf"
        n_weeks = [3]
        n_groups = [3, 3]#[3, 4, 5]
        group_size = [3]
        precise_problem_name = f"sgolf_{n_weeks[0]}-{n_groups[0]}-{group_size[0]}"

    elif "sudk-v" in problem:
        precise_problem_name = problem

    elif problem.rsplit("-", 1)[0] in OTHER_EXAMPLES:
        precise_problem_name = problem

    else:
        raise Exception("Invalid problem chosen.")

    hyperparams["problem_name"] = precise_problem_name

    return precise_problem_name


def publish_folder(hyperparams: dict, base_folder:str, model_path:str):
    train_logs_file = "train_logs.json"
    # List all json files in folder model_path, that start with "test_logs_" and end with ".json"
    if not os.path.isdir(model_path):
        print(f"ERR: Searching for model: Could not find folder {model_path}")
        return
    test_logs_files = [f for f in os.listdir(model_path) if f.startswith("test_logs_") and f.endswith(".json")]
    end_folder = os.path.basename(os.path.normpath(base_folder))

    publish_data_file(hyperparams, model_path, end_folder, train_logs_file, config_fields=["params", "learnable_params"])
    for test_logs_f in test_logs_files:
        hyperparams["test_problem_name"] = test_logs_f.replace("test_logs_", "").replace(".json", "")
        publish_data_file(hyperparams, model_path, end_folder, test_logs_f, config_fields=[])


def publish_data_file(hyperparams: dict, model_path:str, end_folder:str, data_file:str, config_fields: list[str] = []):
    data_path = os.path.join(model_path, data_file)
    data = load_json(data_path)
    if data is None:
        return

    # Automatically identify fields in data dictionary that are lists
    list_fields = [k for k, v in data.items() if isinstance(v, list) and len(v) > 0]
    extra_config = {k: v for k, v in data.items() if k in config_fields}
    wandb_run = create_wandb_logger(hyperparams | extra_config | {"base_folder": end_folder}, is_test=(data_file != "train_logs.json"))

    max_len = max(len(data[field_name]) for field_name in list_fields)
    for i in range(max_len):
        # List fields are logged with a common index
        log_obj = {field_name: data[field_name][i] for field_name in list_fields if i < len(data[field_name])}
        wandb_run.log(log_obj)

    # Log non-list fields
    wandb_run.log({k: v for k, v in data.items() if (not isinstance(v, list) and k not in config_fields)})


def load_json(path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        print(f"ERR: {e}")
        return None
    if not isinstance(data, dict):
        print(f"ERR: Not a JSON object, path : {path}")
        return None
    return data

def create_empty_logs():
    logs = {}

    logs["test_time_instance"] = []
    logs["instance_solved"] = []
    logs["n_iters"] = []
    logs["partial_accuracy"] = []
    return logs


def create_wandb_logger(config_metadata: dict, is_test: bool = False):
    wandb_run = wandb.init(
        # Set the wandb entity where your project will be logged (generally your team name).
        entity="sigma-signup-polytechnique",
        # Set the wandb project where this run will be logged.
        project=f"tmptest-autowandb{'-test' if is_test else '-train'}",
        # Track hyperparameters and run metadata.
        config=config_metadata,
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
    assert (len(PROBLEMS) == 1 or len(PROBLEMS) == len(HYPERPARAMS)), \
            "Must specify the same number of hyperparams and problems (unless only one problem)"
    assert (len(BASE_FOLDERS) == 1 or len(BASE_FOLDERS) == len(PROBLEMS)), \
            "Must specify the same number of base folders and problems (unless only one base folder, used for all)"
    if len(PROBLEMS) == 1:
        for h in HYPERPARAMS:
            main(PROBLEMS[0], h, BASE_FOLDERS[0])
    else:
        for i,(p,h) in enumerate(zip(PROBLEMS, HYPERPARAMS)):
            bf = BASE_FOLDERS[i] if (len(BASE_FOLDERS) == len(PROBLEMS)) else BASE_FOLDERS[0]
            main(p, h, bf)

#!/usr/bin/env python
"""
Sudoku problem in CPMpy for Consformer integration
"""

from .sudoku import *
from .gcol import *
from .examples.carsequencing.prob001_car_sequence import *
from .examples.prob010_social_golfers import *
from .examples.sudoku_variants import sudoku_chaos_killer, sudoku_chockablock, sudoku_ratrun1, sudoku_removeandrepeat, sudoku_schrodingers_flatmates, sudoku_schrodingers_rat, sudoku_zeroville
from .examples.sudoku_variants_adapted import VARIANTS as ADAPTED_SUDOKU_VARIANTS
from .examples.sudoku_variants_explicit import VARIANTS as EXPLICIT_SUDOKU_VARIANTS
from .examples.other_examples import OTHER_EXAMPLES
from .cardinality import build_simple_cardinality_models, build_grid_cardinality_model, sudoku_to_grid_cardinality_dataset, build_simple_cardinality_models_w_ineq
from .heterogenous import build_simple_heterogenous_models, build_simple_heterogenous_models_alldiff_w_neq
from .constants import *
from cpmpy.model import Model
from cpmpy.consformer.gui import SudokuVisualization, GCOLVisualization
from cpmpy.solvers.consformer import CPM_consformer
from cpmpy.consformer.model.consformer import get_model_name
from cpmpy.transformations.get_variables import get_variables
from cpmpy.expressions.core import Comparison

import torch
import copy
import os
import json
import wandb
from natsort import natsorted
from random import randrange


# Problems and path specifications
BASE_FOLDERS = [
    # "../_results/debug_gcol_11_2026",
    # "../_results/test_gcol_decomp",
    # "../_results/dbg_decomp",
    # "../_results/tst_globals",
    # "../_results/tst_gcol10",
    # "../_results/csplib_test_decomp",
    # "../_results/sudoku_vars_test",
    "../_results/othr_exs",
]

PROBLEMS = [
    # "heterogenous-test",


    # "graph-coloring-10",
    # "graph-coloring-10",
    # "graph-coloring-10",

    # ("graph-coloring-10", "graph-coloring-10-ood"),
    # ("graph-coloring-10", "graph-coloring-10-ood"),
    # ("graph-coloring-10", "graph-coloring-10-ood"),
    # "graph-coloring",
    # "graph-coloring",
    # "graph-coloring",
    # "graph-coloring",
    # ("graph-coloring", "graph-coloring-ood"),
    # ("graph-coloring", "graph-coloring-ood"),
    # ("graph-coloring", "graph-coloring-ood"),
    # ("graph-coloring", "graph-coloring-ood"),
    # "sudoku",
    # "sudoku-neq",
    # "sudoku-neq",
    # "sudoku-neq",
    # ("sudoku", "sudoku-ood"),
    # ("sudoku-neq", "sudoku-ood"),
    # ("sudoku-neq", "sudoku-ood"),
    # ("sudoku-neq", "sudoku-ood"),
    "car-sequencing",
    # ("car-sequencing", "car-sequencing-ood"),
]

HYPERPARAMS = [
    # {"loss_dim":2, "quad_regularizer_coef":1.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 2_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    # {"loss_dim":2, "quad_regularizer_coef":0.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 2_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},

    # {"loss_dim":0, "quad_regularizer_coef":0.0, "lin_regularizer_coef":1.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 5, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},

    # CAR SEQUENCING ==== (6 variables per car + 180 parameters, so 1380 for 200 cars: the batch size is limited by the memory)
    # Train with "car-sequencing": with ("car-sequencing", "car-sequencing-ood") and train_proportion 1.0, the OOD set would be the
    # validation set, and all instances would be padded to its 400 cars. Use that pair with TRAIN = False, to evaluate on the OOD set.
    # TEST_BATCH_SIZE = 4 (constants.py) is enough for 8 GB of GPU memory.
    {"loss_dim":2, "use_nested_loss_dim":True,
     "batch_size":4, "assignment_augment_factor":32,
     "epochs": 200, "rpe":"learned", "subset_threshold":0.5,
     "ape_dim": 1,
     "layer_count": 4, "train_proportion":4/4, "val_proportion":0.0, "learning_rate":0.0001,
    #  "hidden_size": 256, "head_count":6,
     "domain_encoding":"no"
     },

    # GCOL 10-color ====
    # {"loss_dim":2, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 5_000, "rpe":"mask", "ape_dim": 1, "layer_count": 7, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":1, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 5_000, "rpe":"mask", "ape_dim": 1, "layer_count": 7, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":0, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 5_000, "rpe":"mask", "ape_dim": 1, "layer_count": 7, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    
    # {"loss_dim":2, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 5_000, "rpe":"mask", "ape_dim": 1, "layer_count": 7, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":1, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 5_000, "rpe":"mask", "ape_dim": 1, "layer_count": 7, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":0, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 5_000, "rpe":"mask", "ape_dim": 1, "layer_count": 7, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},


    # GCOL ====
    # {"loss_dim":2, "use_nested_loss_dim":False, "quad_regularizer_coef":1.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":2, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":1, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":0, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    
    # {"loss_dim":2, "use_nested_loss_dim":False, "quad_regularizer_coef":1.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":2, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":1, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":0, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},


    # SUDOKU ====
    # {"loss_dim":0, "int_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 30, "rpe":"mask", "ape_dim": 2, "subset_threshold":0.5, "layer_count": 7, "train_proportion":0.9, "val_proportion":0.1, "learning_rate":0.0001},
    # {"loss_dim":2, "int_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3000, "rpe":"mask", "ape_dim": 2, "subset_threshold":0.5, "layer_count": 7, "train_proportion":0.9, "val_proportion":0.1, "learning_rate":0.0001},
    # {"loss_dim":1, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 2, "layer_count": 7, "subset_threshold":0.5, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":2, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 2, "layer_count": 7, "subset_threshold":0.5, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":1, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 2, "layer_count": 7, "subset_threshold":0.5, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":0, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 2, "layer_count": 7, "subset_threshold":0.5, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    
    # {"loss_dim":1, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 2, "layer_count": 7, "subset_threshold":0.5, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":2, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 2, "layer_count": 7, "subset_threshold":0.5, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":1, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 2, "layer_count": 7, "subset_threshold":0.5, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},
    # {"loss_dim":0, "use_nested_loss_dim":False, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 3_000, "rpe":"mask", "ape_dim": 2, "layer_count": 7, "subset_threshold":0.5, "train_proportion":1.0, "val_proportion":1.0, "learning_rate":0.0001},


    # {"loss_dim":0, "quad_regularizer_coef":1.0, "lin_regularizer_coef":0.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 5_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},

    # {"loss_dim":2, "quad_regularizer_coef":0.0, "lin_regularizer_coef":0.1, "batch_size":512, "assignment_augment_factor":1, "epochs": 2_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
    # {"loss_dim":2, "quad_regularizer_coef":0.0, "lin_regularizer_coef":10.0, "batch_size":512, "assignment_augment_factor":1, "epochs": 2_000, "rpe":"mask", "ape_dim": 1, "layer_count": 4, "train_proportion":0.85, "val_proportion":0.15, "learning_rate":0.0001},
]


def main(problem, hyperparams, base_folder):
    print("============= Parameters =============")
    if type(problem) == str:
        test_problem = problem
    elif type(problem) == tuple and len(problem) == 2:
        problem, test_problem = problem
    else:
        raise Exception("Invalid problem type specified (expected str or tuple pair)")
    print(f"Problem: {problem}")
    print(f"    Test problem: {test_problem}")
    print(f"Hyperparams: {hyperparams}\n")
    dir = os.path.join(base_folder)
    os.makedirs(dir, exist_ok=True)
    # torch.manual_seed(0xdeadbeef)
    print("=== DEVICE available: ", ("CUDA" if torch.cuda.is_available() else "cpu"))

    # Note: as of this comment, this call of load_problem (even if not running training) is necessary,
    #       esp. because of the function setting hyperparams["problem_name"] dynamically for some problems.
    models, train_data, train_data_labels, train_variable_mask, visualizer = load_problem(problem, hyperparams)
    # With the full training set used for training (train_proportion == 1.0), a val_proportion > 0
    # takes the validation instances from the test set (its first val_proportion instances) instead.
    val_from_test = (TRAIN and hyperparams.get("train_proportion", 0) >= 1.0
                     and hyperparams.get("val_proportion", 0) > 0)
    if EVAL or SOLVE_CP or val_from_test:
        test_models, test_data, test_data_labels, test_variable_mask, visualizer = load_problem(test_problem, hyperparams, is_test=True)

    model_path = f"{base_folder}/{get_model_name(hyperparams, hyperparams["problem_name"])}"
    print("=> Model path: ", model_path)

    if TRAIN:
        print(f"=> Loaded {len(train_data if train_data is not None else models)} {'training instances' if train_data is not None else 'train models'}.")# and {len(test_data if test_data is not None else [])} test instances.")
        # TODO: if len = 0 then nothing loaded! should probably raise an error
        val_kwargs = {}
        if val_from_test:
            print(f"=> Validation instances taken from the test set (val_proportion={hyperparams['val_proportion']}).")
            val_kwargs = dict(val_models=test_models, val_data=test_data, val_data_labels=test_data_labels,
                              val_variable_mask=test_variable_mask)
        solver = train(models, hyperparams, train_data, train_variable_mask,
                    data_labels=train_data_labels, model_save_path=model_path, train_log=TRAIN_LOG, **val_kwargs)
    if EVAL:

        # TEST TEMP:
        test_models = copy.deepcopy(models)
        test_data = copy.deepcopy(train_data)
        test_variable_mask = copy.deepcopy(train_variable_mask)


        print(f"=> Loaded {len(test_data if test_data is not None else test_models)} {'test instances' if test_data is not None else 'test models'}.")
        validate(test_models[:TEST_MAX_INSTANCE_COUNT], hyperparams,
                 test_data[:TEST_MAX_INSTANCE_COUNT] if test_data is not None else None,
                 test_variable_mask[:TEST_MAX_INSTANCE_COUNT] if test_variable_mask is not None else None,
                 model_path, TEST_MAX_ITERS, global_log=VALIDATION_LOG, log_per_iter=VALIDATION_PER_ITER_LOG,
                 use_best_model=USE_BEST_MODEL, visualizer=visualizer, visualize_attention=VISU_ATTN, batch_size=TEST_BATCH_SIZE)
    if SOLVE_CP:
        print(f"=> Loaded {len(test_data if test_data is not None else test_models)} {'test instances' if test_data is not None else 'test models'}.")
        solve_cp(test_models[:TEST_MAX_INSTANCE_COUNT] if type(test_models) == type([]) else test_models, 
                 test_data[:TEST_MAX_INSTANCE_COUNT] if test_data is not None else None, test_variable_mask)

    # sudoku_pretty_print(var_dict, "puzzle", DIM, test_instance.int() != 0)

def load_problem(problem, hyperparams, is_test=False):
    visualizer = None
    train_data = None
    test_data = None
    train_data_labels = None
    test_data_labels = None
    train_variable_mask = None
    test_variable_mask = None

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
                # model_path = "./cpmpy/consformer/model/test_saved_generic_models/to_validate_25_03_2026/generic-consformer_sudoku_3x3_39_50_ape_dim-2_epochs-5000_layer_count-7"
                train_data, train_data_labels, test_data, test_data_labels = load_datasets_torch(
                    train_data_path_x = f"../Consformer/data/sudoku/sudoku_{data_range}_train.pt",
                    train_data_path_y = f"../Consformer/data/sudoku/labels_{data_range}_train.pt",
                    test_data_path_x = f"../Consformer/data/sudoku/sudoku_{data_range}_test.pt",
                    test_data_path_y = f"../Consformer/data/sudoku/labels_{data_range}_test.pt",
                )
            elif DIM == 4:
                train_data, train_data_labels, test_data, test_data_labels = load_datasets_csv("./examples/consformer/sudoku4x4/16x16Dataset.csv", 0.95, 0.05)
            elif DIM == 5:
                train_data, train_data_labels, test_data, test_data_labels = \
                    load_datasets_csv("./examples/consformer/sudoku5x5/25x25Dataset.csv", has_labels=False)
                pass

        if VISUALIZE_INSTANCE and EVAL:
            visualizer = SudokuVisualization()

        if (problem == "sudoku" or problem == "sudoku-broken" or problem == "sudoku-synthetic" or problem == "sudoku-ood"
            or problem == "sudoku16"):
            model = build_sudoku_N(DIM)
            models = [model]
            test_models = [copy.deepcopy(model)]

        if problem == "sudoku-neq" or problem == "sudoku16-neq":
            model = build_sudoku_N_neq(DIM)
            models = [model]
            test_models = [copy.deepcopy(model)]

        if problem == "het-sudoku-static" :
            model = build_static_het_sudoku_N(DIM)
            models = [model]
            test_models = [copy.deepcopy(model)]

        if problem == "het-sudoku" or problem == "het-sudoku-broken":
            models = [
                build_het_sudoku_N(DIM, ins_data.view(DIM**2, DIM**2), ins_labels.view(DIM**2, DIM**2))
                for ins_data, ins_labels in zip(train_data, train_data_labels)
            ]
            test_models = [
                build_het_sudoku_N(DIM, ins_data.view(DIM**2, DIM**2), ins_labels.view(DIM**2, DIM**2))
                for ins_data, ins_labels in zip(test_data, test_data_labels)
            ]
        
        if problem == "het-sudoku-neq":
            models = [
                build_het_sudoku_N_neq(DIM, ins_data.view(DIM**2, DIM**2), ins_labels.view(DIM**2, DIM**2))
                for ins_data, ins_labels in zip(train_data, train_data_labels)
            ]
            test_models = [
                build_het_sudoku_N_neq(DIM, ins_data.view(DIM**2, DIM**2), ins_labels.view(DIM**2, DIM**2))
                for ins_data, ins_labels in zip(test_data, test_data_labels)
            ]

        if problem == "sudoku-broken" or problem == "het-sudoku-broken":
            train_data = torch.masked_fill(train_data, torch.rand(train_data.shape) < 0.25, 0.0)
            test_data = torch.masked_fill(test_data, torch.rand(test_data.shape) < 0.25, 0.0)

        train_variable_mask = (train_data == 0) if train_data is not None else None
        test_variable_mask = (test_data == 0) if test_data is not None else None

    elif problem == "graph-coloring" or problem == "graph-coloring-ood" or problem == "graph-coloring-decomp" or \
        problem == "graph-coloring-10" or problem == "graph-coloring-10-ood":

        if problem == "graph-coloring-10" or problem == "graph-coloring-10-ood":
            vertices_count = 100
            test_vertices_count = 100
            colors_count = 10
        else:
            vertices_count = 50
            test_vertices_count = 50
            colors_count = 5
            
        if problem == "graph-coloring-ood":
            vertices_count = 100
            test_vertices_count = 100
        elif problem == "graph-coloring-10-ood":
            vertices_count = 200
            test_vertices_count = 200

        graph_adj_mat_train, graph_adj_mat_test = load_adj_mat_torch(
            f"../Consformer/data/graph_coloring/graphcoloring_{vertices_count}_vert_{colors_count}_color_train.pt",
            f"../Consformer/data/graph_coloring/graphcoloring_{test_vertices_count}_vert_{colors_count}_color_test.pt",
        )
        precise_problem_name = f"gcol_{vertices_count}_{colors_count}"

        # if VISUALIZE_INSTANCE and EVAL:
        #     visualizer = GCOLVisualization()

        models = []
        test_models = []
        # Only the models of the requested set are built (the test set is also loaded
        # for validation when train_proportion == 1.0, see main)
        if TRAIN and not is_test:
            if problem == "graph-coloring-decomp":
                models = build_gcol_decomp_5c(graph_adj_mat_train, colors_count)
            else:
                models = build_gcol(graph_adj_mat_train, colors_count)
        if is_test:
            if problem == "graph-coloring-decomp":
                test_models = build_gcol_decomp_5c(graph_adj_mat_test, colors_count)
            else:
                test_models = build_gcol(graph_adj_mat_test, colors_count)
        
    elif problem == "car-sequencing" or problem == "car-sequencing-ood":
        precise_problem_name = "carseq_100_200" if problem == "car-sequencing" else "carseq_200_400"

        # Only the models of the requested set are built (see graph coloring)
        # models = []
        # test_models = []
        # if problem == "car-sequencing-ood":
        #     if not is_test:
        #         raise Exception("car-sequencing-ood is only a test problem: use (\"car-sequencing\", \"car-sequencing-ood\").")
        #     test_models = build_car_sequencing(load_car_sequencing_ood())
        # else:
        all_models = load_car_seq_models()
        # models, test_models = all_models[:-2], all_models[-2:]
        models, test_models = copy.deepcopy(all_models), copy.deepcopy(all_models)
        # models, test_models = copy.deepcopy(all_models), []
    
    elif problem == "social-golfers":
        import itertools
        # precise_problem_name = f"sg_{n_weeks}-{n_groups}-{group_size}"
        all_models = []
        n_weeks = [4]
        n_groups = [4, 4, 4, 4]#[3, 4, 5]
        group_size = [4]
        precise_problem_name = f"sgolf_{n_weeks[0]}-{n_groups[0]}-{group_size[0]}"
        for nw, ng, gs in itertools.product(n_weeks, n_groups, group_size):
        # for nw, ng, gs in [(4, 4, 3)]: #, (4, 4, 4), (5, 4, 4)]:
            all_models.append(social_golfers(nw, ng, gs))
        # models, test_models = all_models[:-2], all_models[-2:]
        models, test_models = copy.deepcopy(all_models), copy.deepcopy(all_models)

    elif problem.startswith("ad-sudk-v"):  # adapted sudoku variants, see examples/sudoku_variants_adapted (before "sudk-v", which it contains)
        num = int(problem[-1])
        precise_problem_name = problem
        models = [ADAPTED_SUDOKU_VARIANTS[num].get_model()]
        test_models = copy.deepcopy(models)

    elif problem.startswith("ex-sudk-v"):  # explicit sudoku variants, see examples/sudoku_variants_explicit (before "sudk-v", which it contains)
        num = int(problem[-1])
        if EXPLICIT_SUDOKU_VARIANTS[num] is None:
            raise Exception(f"No explicit version of sudk-v{num} (see examples/sudoku_variants_explicit/__init__.py).")
        precise_problem_name = problem
        models = [EXPLICIT_SUDOKU_VARIANTS[num].get_model()]
        test_models = copy.deepcopy(models)

    elif problem.rsplit("-", 1)[0] in OTHER_EXAMPLES:  # "<name>-<size>", see examples/other_examples
        name, size = problem.rsplit("-", 1)
        precise_problem_name = problem
        models, test_models = OTHER_EXAMPLES[name](int(size))

    elif "sudk-v" in problem:
        num = int(problem[-1])
        variations = [sudoku_chaos_killer, sudoku_chockablock, sudoku_ratrun1, sudoku_removeandrepeat, sudoku_schrodingers_flatmates, sudoku_schrodingers_rat, sudoku_zeroville]
        precise_problem_name = problem
        models = [variations[num].get_model()]
        test_models = copy.deepcopy(models)

    elif problem == "cardinality-test":
        # models = build_cardinality_models(dataset_size=4000)
        models = build_simple_cardinality_models(dataset_size=1)
        test_models = build_simple_cardinality_models(dataset_size=60)
        precise_problem_name = "cardinality_easy"

        train_data = torch.zeros(16_000, 12, dtype=torch.long)
        test_data = torch.zeros(60, 12, dtype=torch.long)

        # For more difficulty:
        for i in range(train_data.shape[0]):
            fixed_idx_1 = randrange(0, train_data.shape[1]//4)
            fixed_idx_2 = randrange(train_data.shape[1]//4, 2*(train_data.shape[1]//4))
            train_data[i][fixed_idx_1] = randrange(1, 7 + 1)
            train_data[i][fixed_idx_2] = randrange(1, 4)

        for i in range(test_data.shape[0]):
            fixed_idx_1 = randrange(0, test_data.shape[1]//4)
            fixed_idx_2 = randrange(test_data.shape[1]//4, 2*(test_data.shape[1]//4))
            test_data[i][fixed_idx_1] = randrange(1, 7 + 1)
            test_data[i][fixed_idx_2] = randrange(1, 4)

        train_variable_mask = (train_data == 0) if train_data is not None else None
        test_variable_mask = (test_data == 0) if test_data is not None else None

        if VISUALIZE_INSTANCE and EVAL:
            visualizer = SudokuVisualization()

    elif problem == "cardinality-grid-w-ineq":
        precise_problem_name = f"card_w_ineq"
        models = build_simple_cardinality_models_w_ineq(dataset_size=1)
        test_models = build_simple_cardinality_models_w_ineq(dataset_size=1)

        train_data = torch.zeros(128_000, 12, dtype=torch.long)
        test_data = torch.zeros(100, 12, dtype=torch.long)

        # For more difficulty:
        for i in range(train_data.shape[0]):
            fixed_idx_1 = randrange(0, train_data.shape[1]//4)
            fixed_idx_2 = randrange(train_data.shape[1]//4, 2*(train_data.shape[1]//4))
            train_data[i][fixed_idx_1] = randrange(1, 7 + 1)
            train_data[i][fixed_idx_2] = randrange(1, 4)

        for i in range(test_data.shape[0]):
            fixed_idx_1 = randrange(0, test_data.shape[1]//4)
            fixed_idx_2 = randrange(test_data.shape[1]//4, 2*(test_data.shape[1]//4))
            test_data[i][fixed_idx_1] = randrange(1, 7 + 1)
            test_data[i][fixed_idx_2] = randrange(1, 4)

        train_variable_mask = (train_data == 0) if train_data is not None else None
        test_variable_mask = (test_data == 0) if test_data is not None else None

        if VISUALIZE_INSTANCE and EVAL:
            visualizer = SudokuVisualization()

    elif problem == "cardinality-grid" or problem == "cardinality-grid-16":
        if problem == "cardinality-grid-16":
            model = build_grid_cardinality_model(dim=4)
            precise_problem_name = f"grid_card_16x16"
            train_data, train_data_labels, test_data, test_data_labels = load_datasets_csv("./examples/consformer/sudoku4x4/16x16Dataset.csv")
        else:
            model = build_grid_cardinality_model(dim=3)

            data_range = "39_50"
            # data_range = "65_80"
            precise_problem_name = f"grid_card_{data_range}"
            train_data, train_data_labels, test_data, test_data_labels = load_datasets_torch(
                train_data_path_x = f"../Consformer/data/sudoku/sudoku_{data_range}_train.pt",
                train_data_path_y = f"../Consformer/data/sudoku/labels_{data_range}_train.pt",
                test_data_path_x = f"../Consformer/data/sudoku/sudoku_{data_range}_test.pt",
                test_data_path_y = f"../Consformer/data/sudoku/labels_{data_range}_test.pt",
            )

        train_data = sudoku_to_grid_cardinality_dataset(train_data)
        test_data = sudoku_to_grid_cardinality_dataset(test_data)[:60]
        train_data_labels = None
        test_data_labels = None
        # train_data_labels = sudoku_to_grid_cardinality_dataset(train_data_labels)
        # test_data_labels = sudoku_to_grid_cardinality_dataset(test_data_labels)

        if VISUALIZE_INSTANCE and EVAL:
            visualizer = SudokuVisualization()
        
        train_variable_mask = (train_data == 0) if train_data is not None else None
        test_variable_mask = (test_data == 0) if test_data is not None else None
        models = [model]
        test_models = [copy.deepcopy(model)]

    elif problem == "heterogenous-test" or problem == "heterogenous-test-neq":
        if problem == "heterogenous-test":
            # models = build_simple_heterogenous_models(dataset_size=5_00)
            models = build_simple_heterogenous_models(dataset_size=1)
            test_models = build_simple_heterogenous_models(dataset_size=1)
        else:
            models = build_simple_heterogenous_models_alldiff_w_neq(dataset_size=1)
            test_models = build_simple_heterogenous_models_alldiff_w_neq(dataset_size=1)
        precise_problem_name = problem

        train_data = torch.zeros(512, 12, dtype=torch.long)
        test_data = torch.zeros(10, 12, dtype=torch.long)

        # for i in range(train_data.shape[0]):
        #     fixed_idx_1 = randrange(1, 3)
        #     fixed_idx_2 = randrange(3, 6)
        #     train_data[i][0] = 1
        #     train_data[i][fixed_idx_1] = randrange(2, 4)
        #     train_data[i][fixed_idx_2] = randrange(4, 6)

        # for i in range(test_data.shape[0]):
        #     fixed_idx_1 = randrange(1, 3)
        #     fixed_idx_2 = randrange(3, 6)
        #     test_data[i][0] = 1
        #     test_data[i][fixed_idx_1] = randrange(2, 4)
        #     test_data[i][fixed_idx_2] = randrange(4, 6)

        train_variable_mask = (train_data == 0) if train_data is not None else None
        test_variable_mask = (test_data == 0) if test_data is not None else None

        if VISUALIZE_INSTANCE and EVAL:
            visualizer = SudokuVisualization()

    else:
        raise Exception("Invalid problem chosen.")

    if is_test:
        hyperparams["test_problem_name"] = precise_problem_name
        return test_models, test_data, test_data_labels, test_variable_mask, visualizer 
    else:
        hyperparams["problem_name"] = precise_problem_name
        return models, train_data, train_data_labels, train_variable_mask, visualizer 


def train(cpm_models: Model | list[Model], hyperparams: dict,
          data: torch.Tensor | None = None, 
        #   test_data: torch.Tensor = torch.tensor([]), 
          variable_mask: torch.Tensor | None = None, 
        #   test_variable_mask: torch.Tensor | None = None,
          data_labels: torch.Tensor | None = None,
        #   test_data_labels: torch.Tensor | None = None,
          model_save_path:str="", train_log: bool = False,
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
                            model_save_path=model_save_path, train_log=train_log,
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
             model_path:str="", max_iters=1, global_log: bool=False, log_per_iter: bool=False, use_best_model: bool=True, visualizer=None, visualize_attention: bool=False,
             batch_size: int = 1):
    test_model_path=model_path+ ("_best" if use_best_model else "_final")
    test_logs = create_empty_logs()
    test_logs["max_iters"].append(max_iters)
    # Effective values, as used by CPM_consformer.solve_batch / model_predict
    loss_based_stop = SOLVED_CHECK_BY_LOSS and BREAK_UPON_SOLVE and not log_per_iter
    test_batch_size = 1 if visualizer is not None else max(1, batch_size)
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
                                          batch_size=batch_size, log_per_iter=log_per_iter, visualizer=visualizer,
                                          visualize_attention=visualize_attention, instance_logs=instance_logs)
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
    if global_log:
        wandb_run = create_wandb_run(hyperparams)
        wandb_run.config["max_iters"] = max_iters
        wandb_run.config["loss_based_stop"] = loss_based_stop
        wandb_run.config["test_batch_size"] = test_batch_size
        wandb_run.config["use_best_model"] = use_best_model
        # wandb_run.config["shuffle_test_dataset"] = SHUFFLE_TEST_DATASET
        wandb_run.config["test_max_instance_count"] = TEST_MAX_INSTANCE_COUNT
        for test_time, test_time_wall, instance_solved, n_iters, partial_accuracy in zip(test_logs["test_time_instance"], test_logs["test_time_wall"], test_logs["instance_solved"], test_logs["n_iters"], test_logs["partial_accuracy"]):
            wandb_run.log({
                "test_time_instance":test_time,
                "test_time_wall":test_time_wall,
                "instance_solved":instance_solved,
                "n_iters": n_iters,
                "partial_accuracy": partial_accuracy,
            })
        wandb_run.log({"accuracy":avg_accuracy, "avg_iters":avg_iters})
    save_logs(test_logs | {
            "loss_based_stop": loss_based_stop,
            "test_batch_size": test_batch_size,
            "accuracy":avg_accuracy,
            "avg_iters":avg_iters,
            "max_iters": max_iters,
            "use_best_model": use_best_model,
            # "shuffle_test_dataset": SHUFFLE_TEST_DATASET,
            "test_max_instance_count": TEST_MAX_INSTANCE_COUNT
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
        n_sols, user_vars = mod.solveAll(solver="ortools", time_limit=10)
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

def create_wandb_run(hyperparameters):
    wandb_run = wandb.init(
        # Set the wandb entity where your project will be logged (generally your team name).
        entity="sigma-signup-polytechnique",
        # Set the wandb project where this run will be logged.
        project="consformer-heterogenous-test",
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
    import gc
    assert (len(PROBLEMS) == 1 or len(PROBLEMS) == len(HYPERPARAMS)), \
            "Must specify the same number of hyperparams and problems (unless only one problem)"
    assert (len(BASE_FOLDERS) == 1 or len(BASE_FOLDERS) == len(PROBLEMS)), \
            "Must specify the same number of base folders and problems (unless only one base folder, used for all)"
    if torch.cuda.is_available():
        torch.set_default_device('cuda')

    if len(PROBLEMS) == 1:
        for h in HYPERPARAMS:
            main(PROBLEMS[0], h, BASE_FOLDERS[0])
            gc.collect()
            torch.cuda.empty_cache()
    else:
        for i,(p,h) in enumerate(zip(PROBLEMS, HYPERPARAMS)):
            bf = BASE_FOLDERS[i] if (len(BASE_FOLDERS) == len(PROBLEMS)) else BASE_FOLDERS[0]
            main(p, h, bf)
            gc.collect()
            torch.cuda.empty_cache()

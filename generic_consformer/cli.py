"""
Command line shared by the run scripts (run_sudoku.py, run_graph_coloring.py, run_csplib.py, template.py): the flags of
the method and of its reported hyperparameters, their conversion into the hyperparameters of the library (see
model/consformer.py, get_hyperparameters), and the run itself: train, then solve the test set (or only solve it with CP-SAT).
"""
import argparse
import os
import random

import numpy as np
import torch

from . import pipeline
from .constants import TEST_BATCH_SIZE, USE_BEST_MODEL
from .model.consformer import get_model_name

# t-norm of the relaxation of the logical operators -> loss_dim (see model/criterion.py)
RELAXATIONS = {"godel": 0, "lukasiewicz": 1, "product": 2}


def make_parser(description: str, preset: dict, relaxations: list[str], notes: dict | None = None):
    """
    Parser with the shared flags. preset: their defaults (relaxation, loss, init, layers, heads, hidden_size, dropout,
    epochs, lr, batch_size, subset_threshold, max_iters, results_dir); a default of None is set by the script after parsing,
    and notes[flag] then describes it in the help.
    """
    notes = notes or {}

    def default(key):
        return notes.get(key, f"default: {preset[key]}")

    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    method = parser.add_argument_group("method")
    dedicated = (", or dedicated: the dedicated relaxation of AllDifferent of the original ConsFormer"
                 if "dedicated" in relaxations else "")
    method.add_argument("--relaxation", choices=relaxations, default=preset["relaxation"],
                        help=f"t-norm of the relaxation of the logical operators{dedicated} ({default('relaxation')})")
    method.add_argument("--loss", choices=["standard", "nll"], default=preset["loss"],
                        help="loss of each constraint: standard, 1 - P(holds), or nll, its negative log-likelihood "
                             f"-log P(holds) ({default('loss')})")
    method.add_argument("--init", choices=["soft", "hard"], default=preset["init"],
                        help="initial assignment of the free variables: soft, near-uniform distributions (as the original "
                             f"ConsFormer), or hard, a random value of each domain ({default('init')})")

    hparams = parser.add_argument_group("hyperparameters (as reported in the paper)")
    hparams.add_argument("--layers", type=int, default=preset["layers"], help=f"L, transformer layers ({default('layers')})")
    hparams.add_argument("--heads", type=int, default=preset["heads"], help=f"attention heads ({default('heads')})")
    hparams.add_argument("--hidden-size", type=int, default=preset["hidden_size"],
                         help=f"embedding and hidden size ({default('hidden_size')})")
    hparams.add_argument("--dropout", type=float, default=preset["dropout"], help=f"({default('dropout')})")
    hparams.add_argument("--epochs", type=int, default=preset["epochs"], help=f"({default('epochs')})")
    hparams.add_argument("--lr", type=float, default=preset["lr"], help=f"learning rate of AdamW ({default('lr')})")
    hparams.add_argument("--batch-size", type=int, default=preset["batch_size"], help=f"({default('batch_size')})")
    hparams.add_argument("--subset-threshold", type=float, default=preset["subset_threshold"],
                         help="a variable is updated when its random noise is above it: 1 - rho, with rho the subset "
                              f"ratio of the paper ({default('subset_threshold')})")
    hparams.add_argument("--max-iters", type=int, default=preset["max_iters"],
                         help=f"maximum solving iterations per test instance ({default('max_iters')})")

    run_args = parser.add_argument_group("run")
    run_args.add_argument("--seed", type=int, default=None,
                          help="seed of torch, numpy and random (default: not seeded, as the runs of the paper)")
    run_args.add_argument("--max-test-instances", type=int, default=None,
                          help="solve only the first test instances (default: all)")
    run_args.add_argument("--eval-only", action="store_true",
                          help="no training: solve the test set with the network saved by an earlier run with the same flags")
    run_args.add_argument("--cpsat", action="store_true",
                          help="only solve the test set with OR-Tools CP-SAT (reference, 10 s per instance)")
    run_args.add_argument("--data-dir", default="data", help="folder of the datasets, see README.md, Data (default: data)")
    run_args.add_argument("--results-dir", default=preset["results_dir"],
                          help="the network and its logs are saved in a subfolder named after the hyperparameters "
                               f"({default('results_dir')})")
    return parser


def setup(args):
    """Device (GPU if any, as in the experiments) and optional seed."""
    pipeline.set_default_device()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)


def data_file(args, *parts):
    """Path of a dataset file under --data-dir, with a clear error if it is missing."""
    path = os.path.join(args.data_dir, *parts)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: download the datasets of the original ConsFormer, see README.md (Data).")
    return path


# Defaults of get_hyperparameters for the flags that are left out of the hyperparameters (so of the network's name, see
# get_model_name) when unchanged, as in the runs of the paper.
_LIBRARY_DEFAULTS = {"head_count": 3, "hidden_size": 128, "dropout": 0.1}


def hyperparameters(args, loss_dim: int, use_nested_loss_dim: bool, **fixed):
    """Hyperparameters of the library (see get_hyperparameters): those of the flags, and fixed, the others of the problem."""
    hp = dict(fixed, loss_dim=loss_dim, use_nested_loss_dim=use_nested_loss_dim, log_loss=args.loss == "nll",
              hard_random_init=args.init == "hard", layer_count=args.layers, epochs=args.epochs, learning_rate=args.lr,
              batch_size=args.batch_size, subset_threshold=args.subset_threshold)
    for key, value in {"head_count": args.heads, "hidden_size": args.hidden_size, "dropout": args.dropout}.items():
        if value != _LIBRARY_DEFAULTS[key]:
            hp[key] = value
    return hp


def needs_training_set(args):
    return not (args.eval_only or args.cpsat)


def run(args, hyperparams: dict, train_set, test_set, val_set=None):
    """
    train_set, val_set: (models, data, labels, variable_mask); test_set: (models, data, variable_mask). Data, labels and
    masks are None when the instances are given by their models only (see pipeline.train / validate). train_set and
    val_set are not used with --eval-only or --cpsat (see needs_training_set). hyperparams: with problem_name and
    test_problem_name, used in the names of the network and of the test logs.
    """
    n = args.max_test_instances  # None: all
    test_models, test_data, test_mask = test_set
    test_models = test_models[:n]
    test_data = test_data[:n] if test_data is not None else None
    test_mask = test_mask[:n] if test_mask is not None else None
    print(f"=> {len(test_data) if test_data is not None else len(test_models)} test instances ({hyperparams['test_problem_name']})")

    if args.cpsat:
        pipeline.solve_cp(test_models, test_data, test_mask)
        return

    model_path = os.path.join(args.results_dir, get_model_name(hyperparams, hyperparams["problem_name"]))
    print("=> Model path:", model_path)
    if not args.eval_only:
        models, data, labels, mask = train_set
        val_kwargs = {}
        if val_set is not None:
            val_models, val_data, val_labels, val_mask = val_set
            val_kwargs = dict(val_models=val_models, val_data=val_data, val_data_labels=val_labels, val_variable_mask=val_mask)
        pipeline.train(models, hyperparams, data, mask, data_labels=labels, model_save_path=model_path, **val_kwargs)
    pipeline.validate(test_models, hyperparams, test_data, test_mask, model_path, args.max_iters,
                      use_best_model=USE_BEST_MODEL, batch_size=TEST_BATCH_SIZE, test_max_instance_count=n)

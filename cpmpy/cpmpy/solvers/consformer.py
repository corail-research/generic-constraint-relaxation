#!/usr/bin/env python
#-*- coding:utf-8 -*-
##
## consformer.py
##
"""
"""
import random
from typing import Optional, List
import warnings  # for stdout checking
import os
import time
import json

import torch # TODO: will probably need to move this to supported so import doesn't break other solvers
from torch.utils.data import DataLoader, TensorDataset, Subset
from ..consformer.model.consformer import build_consformer, build_trainer, get_arg_safe, get_hyperparameters
from ..consformer.model.solvers import random_assignment
from ..consformer.model.criterion import (SUPPORTED_CONSTRAINTS_LOSS, build_augmented_predictions_batched, calculate_parallel_loss,
                                          split_augmented_predictions, calculate_sequential_loss, solved_instances,
                                          loss_check_misses_solutions)
from ..consformer.instance import CPM_instance, DOMAIN_FEATURE_COUNT, UNDECOMPOSED_GLOBALS

from .solver_interface import SolverInterface, ExitStatus, SolverStatus
from ..expressions.variables import _BoolVarImpl
from ..consformer.constants import BREAK_UPON_SOLVE, PRINT_FINAL_EVAL_METRICS, SOLVED_CHECK_BY_LOSS, SEP_TOKENS

class CPM_consformer(SolverInterface):
    supported_global_constraints = UNDECOMPOSED_GLOBALS  # globals kept whole, see consformer/instance.py
    supported_reified_global_constraints = frozenset()        

    def __init__(self, cpm_model=None, subsolver=None):
        """
        Arguments:
            cpm_model: Model(), a CPMpy Model() (optional)
            subsolver: None, not used
        """
        if not self.supported():
            raise ModuleNotFoundError("CPM_consformer")

        self.assumption_dict = None
        self.instances: list[CPM_instance] = []
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        # initialise everything else and post the constraints/objective
        super().__init__(name="consformer", cpm_model=cpm_model)

    def supported(self):
        # TODO: import pytorch here, and check that ok / right version, etc.
        return True

    def solveAll(self, time_limit:Optional[float]=None, assumptions:Optional[List[_BoolVarImpl]]=None, solution_callback=None,
                 models: list = [], hyperparams: dict = {}, model_path: str = "", max_iters: int = 200,
                 log_per_iter: bool = False, visualizer=None, visualize_attention: bool = False, **kwargs):

        return self.solve(time_limit, assumptions, solution_callback, models, hyperparams, model_path, max_iters,
                          log_per_iter, visualizer, visualize_attention, **kwargs)

    def solve(self, time_limit:Optional[float]=None, assumptions:Optional[List[_BoolVarImpl]]=None, solution_callback=None,
              model=None, hyperparams: dict = {}, model_path: str = "", max_iters: int = 200,
              log_per_iter: bool = False, visualizer=None, visualize_attention: bool = False, instance_log: dict = {}, **kwargs):
        """
            Arguments:
                time_limit (float, optional):  maximum solve time in seconds 
                assumptions:    list of CPMpy Boolean variables (or their negation) that are assumed to be true.
                                For repeated solving, and/or for use with :func:`s.get_core() <get_core()>`: if the model is UNSAT,
                                get_core() returns a small subset of assumption variables that are unsat together.
                                Note: the or-tools interface is stateless, so you can incrementally call solve() with assumptions, but or-tools will always start from scratch...
                solution_callback (an `ort.CpSolverSolutionCallback` object):   CPMpy includes its own, namely `OrtSolutionCounter`. If you want to count all solutions, 
        """
        # TODO: mb add a verification in the consformer class that var domains are the same 
        #   to say that it's a valid model to load
        # (even better, eventually have metadata with pytorch binary file, that gives names of all vars
        # in the order of vector given to transformer!)
        # also write cpmpy version in case? ex. innate variable ordering might change

        # hetdom idea #1 and #2 fixes!!

        if not model_path:
            print("model_path not specified, no model to load.")
            return False

        if not model:
            print("cpmpy model not specified, no instance to load.")
            return False

        self += model.constraints
        has_sol = self._solve_instances([self.instances[-1]], hyperparams, model_path, max_iters, {}, log_per_iter,
                                        visualizer, visualize_attention, [instance_log])[0]

        self.cpm_status = SolverStatus(self.name)
        self.cpm_status.solve_time = -1
        self.cpm_status.exitstatus = ExitStatus.FEASIBLE if has_sol else ExitStatus.UNKNOWN

        return has_sol

    def solve_batch(self, models: list, hyperparams: dict = {}, model_path: str = "", max_iters: int = 200, batch_size: int = 1,
                    log_per_iter: bool = False, visualizer=None, visualize_attention: bool = False, instance_logs: list | None = None):
        """
        Solves the cpmpy models batch_size at a time: every iteration of the network runs on the whole batch at once, and so does
        the solved check with SOLVED_CHECK_BY_LOSS (else cpmpy, per instance). With BREAK_UPON_SOLVE, a solved instance leaves
        its batch and the others continue. The network is loaded once. batch_size 1 is solve() on each model; a visualizer forces it.
        Returns one bool per model (solution found, checked by cpmpy), and fills instance_logs (one dict per model, if given):
        n_iters, partial_accuracy, and two times: time_wall, from the start of its batch to its stop (as seen by the user),
        and time_share, its setup plus its share of every iteration (time of the iteration / number of instances in the batch).
        """
        batch_size = 1 if visualizer is not None else max(1, batch_size)
        logs = instance_logs if instance_logs is not None else [{} for _ in models]
        networks, results = {}, []
        for start in range(0, len(models), batch_size):  # instances built per batch: only one batch of them is kept in memory
            batch = [CPM_instance(m.constraints) for m in models[start:start + batch_size]]
            results += self._solve_instances(batch, hyperparams, model_path, max_iters, networks, log_per_iter, visualizer,
                                             visualize_attention, logs[start:start + batch_size], first_index=start, total=len(models))
        return results

    def _solve_instances(self, instances: list[CPM_instance], hyperparams, model_path, max_iters, networks: dict, log_per_iter,
                         visualizer, visualize_attention, instance_logs: list, first_index=0, total=None):
        """
        Solves a batch of (not yet decomposed) instances, see solve_batch. Their base domain is the one the network was trained
        on (see _training_domain), else their own. The batch is split into sub-batches of instances with the same domains, base
        and augmented: each instance is then solved exactly as alone (same one-hot dimension, network and
        losses; the padding to the largest instance is masked by the network). With the 2D positional encoding (ape_dim 2,
        whose positions depend on the sequence length), also with the same number of variables, as padding would move them.
        networks: the loaded networks, by domain size.
        """
        t0 = time.perf_counter()
        setup = []
        for instance in instances:
            t = time.perf_counter()
            instance.decompose_model(instance.base_cpm_expr)
            setup.append(time.perf_counter() - t)
        ape_2d = get_hyperparameters(instances[0].domain_size, hyperparams)["ape_dim"] == 2
        groups, domain = {}, self._training_domain(model_path)
        for k, i in enumerate(instances):
            lb, ub = domain or (i.domain_lb, i.domain_ub)
            if i.domain_lb < lb or i.domain_ub > ub:
                raise Exception(f"The domain of the instance [{i.domain_lb}, {i.domain_ub}] is outside of the one the network was trained on [{lb}, {ub}].")
            # the augmented domain must contain the base one
            key = (lb, ub, min(lb, i.aug_domain_lb), max(ub, i.aug_domain_ub), i.var_count if ape_2d else None)
            groups.setdefault(key, []).append(k)

        results = [False] * len(instances)
        for (lb, ub, aug_lb, aug_ub, _), ks in groups.items():
            group = [instances[k] for k in ks]
            t = time.perf_counter()
            for instance in group:
                instance.initialize_base_model(lb, ub - lb + 1, max(i.var_count for i in group))
                instance.initialize_augmented_model(aug_lb, aug_ub - aug_lb + 1, max(i.aug_var_count for i in group))
            init_time = (time.perf_counter() - t) / len(group)

            D = ub - lb + 1
            if D not in networks:
                network = build_consformer(get_hyperparameters(D, hyperparams), model_path).to(self.device)
                network.eval()  # inference: no dropout, as in the trainer's validation
                networks[D] = network
            if not self.is_compatible_model(networks[D]):
                # TODO: print a warning and/or return an understandable status
                continue

            preds, predict_logs = self.model_predict(networks[D], group, max_iters, log_per_iter=log_per_iter,
                                                     visualizer=visualizer, visualize_attention=visualize_attention,
                                                     hard_random_init=get_hyperparameters(D, hyperparams)["hard_random_init"])
            for k, instance, p, plog in zip(ks, group, preds, predict_logs):
                log = instance_logs[k]
                log["n_iters"] = plog["n_iters"]
                log["time_wall"] = plog["time_stop"] - t0
                log["time_share"] = setup[k] + init_time + plog["time_share"]
                results[k] = self._finalize(instance, p, log, plog["per_iter"], hyperparams, log_per_iter,
                                            f"Instance {first_index + k + 1}/{total or len(instances)}")
        return results

    @staticmethod
    def _training_domain(model_path):
        """(lb, ub) merged over the training instances, saved by train() with the weights, None if there is no such file."""
        path = os.path.join(model_path.removesuffix("_best").removesuffix("_final"), "domain.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return tuple(json.load(f))

    def _finalize(self, instance: CPM_instance, preds, log: dict, per_iter_logs: list, hyperparams, log_per_iter, name):
        """Final verdict (cpmpy) and metrics of an instance, from its final predictions preds (1, max_var_count, D)."""
        instance.set_variables_onehot(preds, ignore_var_inds=True)  # pre-assigned ones too: the models may share variables
        has_sol = instance.get_accuracy()
        log["partial_accuracy"] = instance.get_partial_accuracy()

        line = f"{name} - \t{log['n_iters']} iters"
        if PRINT_FINAL_EVAL_METRICS:
            losses = self.final_loss_variants(preds, instance, get_hyperparameters(instance.merged_domain_size, hyperparams)["log_loss"])
            loss_str = " ".join(f"ld{ld}={losses[ld]:.4f}" for ld in (0, 1, 2))
            line += f" \tpacc={log['partial_accuracy']:.4f}\tloss {loss_str}"
        print(f"{line} \t{'solved' if has_sol else 'timeout'}")

        if log_per_iter:
            import wandb
            wandb_test = wandb.init(
                entity="sigma-signup-polytechnique",
                project="consformer-heterogenous-test-per-instance",
                config=hyperparams,
                reinit=True,
            )
            wandb_test.config["architecture"] = "Transformer"
            for log_t in per_iter_logs:
                wandb_test.log({
                    "partial_accuracy": log_t["partial_accuracy"],
                    "var_change_rate": log_t["var_change_rate"],
                })
        return has_sol
    
    # TODO: have a function to evaluate performance over dataset, to leverage
    #       parallelism and not need to call solve in a loop
    def evaluate(self, hyperparams: dict = {},
                 test_data_path_x: str = "", test_data_path_y: str = ""):
        raise NotImplementedError("Evaluation function not implemented for Consformer yet.")

    def train(self, models: list, data: torch.Tensor | None = None, data_labels: torch.Tensor | None = None,
            #   test_data: torch.Tensor = torch.tensor([]), test_data_labels: torch.Tensor | None = None,
              variable_mask: torch.Tensor | None = None,# test_variable_mask: torch.Tensor | None = None,
              hyperparams: dict = {}, model_save_path: str = "", train_log: bool = False,
              val_models: list | None = None, val_data: torch.Tensor | None = None,
              val_data_labels: torch.Tensor | None = None, val_variable_mask: torch.Tensor | None = None):
        """
            Validation set:
                - By default, the validation set is the slice [train_proportion; train_proportion + val_proportion]
                  of the training set.
                - If val_models is given (an external set, ex. the test set), train_proportion must be 1.0
                  (the whole training set is used for training), and the validation set is the first
                  int(val_proportion * size) instances of the external set (models, data, labels, masks, following
                  the same rules as the training set). Its labels are ignored if the training set has none.
        """


        # TODO: work on overhaul of this function, esp. tensors which receive almost the exact same transformation with duplicate code
        #       (for labels, could just initialize as torch zeros like domain_features no? then would just have to make sure that, later,
        #       the boolean "has_labels" is actually used instead of just "is None", so that labels are ignored and not used as zeros)
        #       and so could have a single loop on [constraint_graph, model_variable_mask, ...] with all the logic once, and easier to add
        #       features in the future if needed.
        
        # TODO: might need to seperate this functions in parts, ex. initialize_models, verify_data, build_dataset then call train()...

        # TODO: this default should be taken from a same common place as the one in cpmpy/consformer/model/consformer.py
        #       to avoid potential problems if modified
        batch_size = get_arg_safe(hyperparams, "batch_size", 512)
        synthetic_dataset_size = get_arg_safe(hyperparams, "synthetic_dataset_size", 1024)
        train_prop = get_arg_safe(hyperparams, "train_proportion", 0.7)
        val_prop = get_arg_safe(hyperparams, "val_proportion", 0.3)
        domain_encoding = get_arg_safe(hyperparams, "domain_encoding", "no", allowed=["no", "basic"])

        # TODO: eventually control where model weights are saved

        # TODO: document expected input type (train_data is a list of values, in the lexicographic order of variable names, etc.),
            # also. need to check dimensions to determine if there are batches or no? or just expect a 2d shape for data?
        # as well as documenting meaning of variable_mask

        # For heterogenous-domains vars., will have to decide between :
            # (1) interval going from min to max 
            #       (and will have to somehow penalize/filter out impossible vals)
            # (2) interval would become abstract,
            #       from 0 to D-1 where each value represents a possible value in domain of size D

        # An external validation set (ex. the test set) is only used when the whole training set is used for training.
        # It is cut down to its first val_proportion instances before being added, to avoid decomposing unused models.
        has_external_val = val_models is not None
        val_dataset_size = 0
        if has_external_val:
            if train_prop < 1.0:
                raise Exception(f"An external validation set was given to training, but train_proportion={train_prop} < 1.0 "
                                f"(it is only used when the whole training set is used for training).")
            val_models, val_data, val_data_labels, val_variable_mask, val_dataset_size = self._take_external_val_subset(
                val_models, val_data, val_data_labels, val_variable_mask, val_prop, synthetic_dataset_size)
            if val_dataset_size == 0:
                print(f"=> External validation set is empty with val_proportion={val_prop}: training without validation.")
                has_external_val = False

        for m in models:
            self += m.constraints
        train_instance_count = len(self.instances)
        if has_external_val:
            for m in val_models:
                self += m.constraints
        for instance in self.instances:
            instance.decompose_model(instance.base_cpm_expr)

        # Domains and sequence lengths are merged over all instances (training and external validation),
        # so that both sets share the same one-hot dimension and padding.
        # # TODO: will have to be fixed when instances don't have the same domain_size, in case need max of all domains or other..
        domain_min = min(i.domain_lb for i in self.instances)
        domain_max = max(i.domain_ub for i in self.instances)
        merged_domain_size = (domain_max - domain_min + 1)
        max_var_count = max([i.var_count for i in self.instances])

        aug_domain_min = min(i.aug_domain_lb for i in self.instances)
        aug_domain_max = max(i.aug_domain_ub for i in self.instances)
        aug_merged_domain_size = (aug_domain_max - aug_domain_min + 1)
        aug_max_var_count = max([i.aug_var_count for i in self.instances])

        for instance in self.instances:
            instance.initialize_base_model(domain_min, merged_domain_size, max_var_count)
            instance.initialize_augmented_model(aug_domain_min, aug_merged_domain_size, aug_max_var_count)

        if not self.is_instance_supported():
            raise Exception("Model instances are not supported by the solver.")

        train_cpm_instances = self.instances[:train_instance_count]
        has_labels = (data_labels is not None)

        dataset = TensorDataset(*self._build_split_tensors(
            train_cpm_instances, data, data_labels, variable_mask, max_var_count, domain_encoding,
            synthetic_dataset_size, split_name="training"))

        cutoff = int(train_prop*len(dataset))
        train_loader = DataLoader(Subset(dataset, range(0, cutoff)), batch_size=batch_size, shuffle=False)

        if has_external_val:
            if has_labels and val_data_labels is None:
                raise Exception("Training set has labels, but the external validation set has none.")
            # Labels of the validation set are only used if the training set has labels (single has_labels flag in trainer)
            val_dataset = TensorDataset(*self._build_split_tensors(
                self.instances[train_instance_count:], val_data, val_data_labels if has_labels else None, val_variable_mask,
                max_var_count, domain_encoding, val_dataset_size, split_name="validation"))
            test_loader = DataLoader(Subset(val_dataset, range(0, len(val_dataset))), batch_size=batch_size, shuffle=False)
            test_cpm_instances = self.instances[train_instance_count:]
        else:
            val_cutoff = cutoff + int(val_prop*len(dataset))
            test_loader = DataLoader(Subset(dataset, range(cutoff, val_cutoff)), batch_size=batch_size, shuffle=False)
            if len(train_cpm_instances) == 1:
                # TODO: test that won't be a problem to have the same object. if so, then clone/deepcopy it.
                test_cpm_instances = train_cpm_instances
            else:
                test_cpm_instances = train_cpm_instances[cutoff:val_cutoff]
                train_cpm_instances = train_cpm_instances[0:cutoff]

        # The domain of the network, needed to load it (see _training_domain)
        self.save_logs([domain_min, domain_max], model_save_path, "domain.json")

        trainer = build_trainer(merged_domain_size, train_loader, test_loader, args=hyperparams, model_save_path=model_save_path,
                                has_labels=has_labels, train_log=train_log, train_cpm_instances=train_cpm_instances, test_cpm_instances=test_cpm_instances)
        train_logs = trainer.train()

        self.save_logs(train_logs, model_save_path, "train_logs.json")

        has_sol = False
        self.cpm_status = ExitStatus.UNKNOWN
        return has_sol
    
    @staticmethod
    def _take_external_val_subset(models: list, data: torch.Tensor | None, data_labels: torch.Tensor | None,
                                  variable_mask: torch.Tensor | None, val_prop: float, synthetic_dataset_size: int):
        """
        Keeps the first int(val_prop * size) instances of an external validation set, where size is the length of
        its data if given, else synthetic_dataset_size for a static model (a single cpmpy Model), else its number of models.
        Returns (models, data, data_labels, variable_mask, kept_size).
        """
        is_static_model = len(models) == 1
        has_data = (data is not None)

        # Length checks done before slicing, which would otherwise hide mismatches
        if not is_static_model and has_data and len(models) != len(data):
            raise Exception(f"Number of cpmpy Models specified ({len(models)}) does not match length of data given to validation ({len(data)}).")
        if has_data and variable_mask is not None and len(data) != len(variable_mask):
            raise Exception(f"Size of variable masks given to validation ({len(variable_mask)}) does not match size of data ({len(data)}).")
        if has_data and data_labels is not None and len(data) != len(data_labels):
            raise Exception(f"Size of labels given to validation ({len(data_labels)}) does not match size of data ({len(data)}).")

        if has_data:
            full_size = len(data)
        elif is_static_model:
            full_size = synthetic_dataset_size
        else:
            full_size = len(models)
        size = int(val_prop * full_size)

        if not is_static_model:
            models = models[:size]
        # Cloned so that the dataset building (which overwrites values fixed by the cpmpy models) never modifies the caller's tensors
        data = data[:size].clone() if has_data else None
        data_labels = data_labels[:size].clone() if (has_data and data_labels is not None) else data_labels
        variable_mask = variable_mask[:size].clone() if (has_data and variable_mask is not None) else variable_mask

        return models, data, data_labels, variable_mask, size

    def _build_split_tensors(self, instances: list[CPM_instance], data: torch.Tensor | None, data_labels: torch.Tensor | None,
                             variable_mask: torch.Tensor | None, max_var_count: int, domain_encoding: str,
                             synthetic_dataset_size: int, split_name: str = "training"):
        """
        Builds the dataset tensors of a set of (already initialized) instances: a single instance is a static model
        (repeated over the data, or over synthetic_dataset_size synthetic assignments if no data), else one instance per data row.
        Returns the tuple (data, [data_labels,] constraint_graph, variable_mask, padding_mask, domain_onehot_mask, domain_features),
        with data_labels only present if given.
        """
        is_static_model = len(instances) == 1
        has_data = (data is not None)
        has_labels = (data_labels is not None)
        has_var_mask = (variable_mask is not None)

        if (has_labels or has_var_mask) and not has_data:
            raise Exception(f"Data labels or variable masks given to {split_name}, but no data.")

        # TODO: maybe move all this boolean data format validation to a function
        # TODO: document these rules, such as
        #       "if data is not specified, we ignore mask and labels (i think?),
        #       and if mask / labels specified, should be same length as data.
        #       and if dynamic models, then data has to be same length, then 1 per model, etc..."
        #       and explain batch_size / assignment_augmentation if kept!!
        #       (aka iff dynamic instances, can set assignment_augmentation which will effectively multiply batch_size, to utilize GPU)
        #       (so if problem not parallelizable or if batch_size=1, the true "batches" will be of size assignment_augmentation)
        #       (BUT, if static instance AND no data /other cases etc..., then useless cuz batch_size already controlling number of assignments seeing as static + no dataset)

        # A problem with a cpmpy.Model per instance needs
        # the same length of data to be interpretable
        if not is_static_model and has_data and len(instances) != len(data):
            raise Exception(f"Number of cpmpy Models specified ({len(instances)}) does not match length of data given to {split_name} ({len(data)}).")

        if has_data and not has_var_mask:
            raise Exception(f"Specified a dataset without variable masks. The {split_name} procedure would not be able to tell which variables are modifiable.")

        if has_data and has_var_mask and len(data) != len(variable_mask):
            raise Exception(f"Size of variable masks given to {split_name} ({len(variable_mask)}) does not match size of data ({len(data)}).")

        if has_data and has_labels and len(data) != len(data_labels):
            raise Exception(f"Size of labels given to {split_name} ({len(data_labels)}) does not match size of data ({len(data)}).")

        if has_data and data.shape[-1] != max_var_count:
            raise Exception(f"Mismatch between maximum sequence length inferred from cpmpy models ({max_var_count}) and corresponding {split_name} data dimension ({data.shape[-1]}).")

        # NOTE: At this point, we must have a dataset specified by user with variable mask.
        #       OR else if dataset not specified by user, then data is empty (all 0s in onehot)
        #       and all will be considered as variables (unless specified by cpmpy Models), of length batch_size

        constraint_graph = torch.stack([i.base_global_adj_matrix for i in instances])
        model_variable_mask = torch.stack([i.base_var_inds for i in instances])
        preassigned_vals = torch.stack([i.base_preassigned_vals for i in instances])
        domain_onehot_mask = torch.stack([i.get_domain_onehot_masks() for i in instances])
        if domain_encoding == "basic" or SEP_TOKENS:  # the separator kinds are in the domain features
            domain_features = torch.stack([i.get_domain_features() for i in instances])
        else:
            domain_features = torch.zeros(len(instances), max_var_count, DOMAIN_FEATURE_COUNT)

        padding_mask = torch.zeros((len(instances), max_var_count), dtype=torch.bool)
        for idx, instance in enumerate(instances):
            padding_mask[idx][instance.var_count:] = 1

        # Generate synthetic data, which is empty and masked to enable random assignments during training
        if not has_data:
            # TODO: test if this logic actually works when specifying no data vs no labels vs only labels... and edge cases
            dataset_size = synthetic_dataset_size if is_static_model else len(instances)
            data = preassigned_vals.clone()
            if is_static_model:
                data = data.repeat(dataset_size, 1)
            variable_mask = torch.ones_like(data).bool()
        else:
            dataset_size = len(data)

        if is_static_model:
            model_variable_mask = model_variable_mask.repeat(dataset_size, 1)
            constraint_graph = constraint_graph.repeat(dataset_size, 1, 1)
            preassigned_vals = preassigned_vals.repeat(dataset_size, 1)
            padding_mask = padding_mask.repeat(dataset_size, 1)
            domain_onehot_mask = domain_onehot_mask.repeat(dataset_size, 1, 1)
            domain_features = domain_features.repeat(dataset_size, 1, 1)

        # Move dataset tensors to GPU if applicable
        data, constraint_graph, variable_mask, padding_mask, domain_onehot_mask, domain_features, model_variable_mask, preassigned_vals = (
            data.to(device=self.device), constraint_graph.to(device=self.device),
            variable_mask.to(device=self.device), padding_mask.to(device=self.device),
            domain_onehot_mask.to(device=self.device), domain_features.to(device=self.device),
            model_variable_mask.to(device=self.device), preassigned_vals.to(device=self.device)
        )
        if has_data and has_labels:
            data_labels = self.list_to_onehot(data_labels, padding_mask=padding_mask)
            data_labels = data_labels.to(device=self.device)

        # A variable can be zero-ed out, both as a constant by the dataset,
        # or by the model's "==" constraints / padding for unequal sequence lengths,
        variable_mask = variable_mask * model_variable_mask

        # Variables specified in cp model take precedence on specified dataset
        # TODO hetdom! eventually have a flag/switch to test idea #1 and #2
        data[~model_variable_mask] = preassigned_vals[~model_variable_mask]
        data = self.list_to_onehot(data, variable_mask, padding_mask=padding_mask)# , domain_size # TODO: when we will have dynamic domains, inputting it might be necessary here

        if has_data and has_labels:
            return (data, data_labels, constraint_graph, variable_mask, padding_mask, domain_onehot_mask, domain_features)
        return (data, constraint_graph, variable_mask, padding_mask, domain_onehot_mask, domain_features)

    def is_compatible_model(self, model: torch.nn.Module):
        # TODO: verify that the problem and variables in self.var_list/domain_size?...
        #       are compatible with pretrained model's dimensions
        return True
    
    def is_instance_supported(self):
        valid = True

        # Variable count check - Not necessary anymore, padding is added to data structures
        # counts = set([i.var_count for i in self.instances])
        # valid &= (len(counts) == 1)


        # Variable domains check, for now only supports homogenous domains
        # lbs = set([i.domain_lb for i in self.instances])
        # ubs = set([i.domain_ub for i in self.instances])
        # valid &= (len(lbs) == 1) and (len(ubs) == 1)

        # Supported constraints check
        constraint_types = set()
        for i in self.instances:
            constraint_types.union(i.constraint_types)

        valid &= len(constraint_types.difference(SUPPORTED_CONSTRAINTS_LOSS)) == 0

        # TODO: will be used when parallelism is included:
        # len(constraint_types.difference(PARALLELIZABLE_CONSTRAINTS_FILTER)) == 0 #?
        # len(constraint_types.difference(PARALLELIZABLE_CONSTRAINTS_FILTER)) == 0 #?
        # len(constraint_types.difference(PARALLELIZABLE_CONSTRAINTS_ADJ)) == 0 #?

        # TODO: have a better error message saying where the err comes from (ex. domain mismatch, or variable count mismatch etc...)

        return valid

    # No autograd (each prediction is the next input: the graph of all the iterations would be kept alive), and inference mode
    # (no version counters / view tracking either, slightly faster than no_grad). The returned predictions are inference
    # tensors: fine for reading (argmax, losses under no_grad), but they cannot be modified in place or used in autograd.
    @torch.inference_mode()
    def model_predict(self, model, instances: list[CPM_instance], max_iters, log_per_iter:bool=False, visualizer=None, visualize_attention:bool=False,
                      hard_random_init:bool=False):
        """
        Iterations of the network on a batch of instances, initialized with the same merged domain and max_var_count (see
        _solve_instances): one forward pass per iteration for the whole batch, padded to its largest instance (padded variables
        are masked in the attention and never updated). With BREAK_UPON_SOLVE, a solved instance leaves the batch: the next
        iterations run on the others only. The solved check covers the batch: SOLVED_CHECK_BY_LOSS, one loss computation for all
        the instances, else cpmpy on each instance whose assignment changed.
        Returns, per instance: its final predictions (1, max_var_count, D), and a log: n_iters, time_stop (perf_counter time of
        its stop), time_share (sum over its iterations of the iteration time / number of instances in the batch), per_iter (with
        log_per_iter: partial_accuracy and var_change_rate of each iteration).
        hard_random_init: initial assignment of the free variables (hyperparameter, see random_assignment).
        """
        lb, D = instances[0].merged_domain_min, instances[0].merged_domain_size
        n_vars = [i.var_count for i in instances]
        stack = lambda tensors: torch.stack(list(tensors)).to(self.device)

        # Inputs of the network, on the device once (then sliced when instances leave the batch)
        padding = stack(torch.arange(i.max_var_count) >= i.var_count for i in instances)
        adj = stack(i.base_global_adj_matrix for i in instances)
        var_inds = stack(i.base_var_inds for i in instances)
        domain_mask = stack(i.get_domain_onehot_masks() for i in instances)
        domain_features = stack(i.get_domain_features() for i in instances)
        preassigned = stack(i.base_preassigned_vals for i in instances)
        one_hot_values = torch.nn.functional.one_hot(torch.where(padding, 0, preassigned - lb), D).to(torch.float32)
        if torch.any(var_inds):  # random initial assignment of the variables
            random_assign = random_assignment(one_hot_values, domain_mask, hard_random_init)
            one_hot_values[var_inds] = random_assign[var_inds]

        # Solved check by the loss (see constants.py): index tensors of the batch built once (loss_cache, reset when it changes)
        by_loss = SOLVED_CHECK_BY_LOSS and BREAK_UPON_SOLVE and not log_per_iter
        flagged = sum(loss_check_misses_solutions(i) for i in instances) if by_loss else 0
        if flagged:
            print(f"WARNING: SOLVED_CHECK_BY_LOSS: {flagged} instance(s) of this batch can have a positive loss on a solution "
                  "(alldifferent with fewer variables than values, or clause of 3+ literals, see LIMITATIONS.md): they may not "
                  "stop at their solutions (only their final prediction is checked by cpmpy), use SOLVED_CHECK_BY_LOSS = False")

        active = list(range(len(instances)))  # instances still iterating, in the order of the batch's rows
        logs = [{"per_iter": [], "time_share": 0.0} for _ in instances]
        final = [None] * len(instances)
        prev_values, loss_cache = None, {}
        partial_acc, solved = [None] * len(active), [False] * len(active)
        last = time.perf_counter()

        for iter_step in range(1, max_iters + 1):
            if visualize_attention:
                generator_preds_onehot, out_logits, attns = model(
                    one_hot_values, adj, var_inds, log_attn=True, padding_mask=padding,
                    domain_mask=domain_mask, domain_features=domain_features
                )
            else:
                generator_preds_onehot, out_logits = model(
                    one_hot_values, adj, var_inds, padding_mask=padding,
                    domain_mask=domain_mask, domain_features=domain_features
                )

            if (log_per_iter or BREAK_UPON_SOLVE):
                # The constraints are only re-checked when the assignment (argmax) changed: same assignment, same verdict
                values = lb + torch.argmax(generator_preds_onehot + domain_mask, dim=-1)  # (b, max_var_count), see onehot_to_values
                changed = [True] * len(active) if prev_values is None else (values != prev_values).any(-1).tolist()
                if not by_loss:
                    cpu_values = values.cpu()  # one transfer for the batch
                    for j in (j for j, c in enumerate(changed) if c):
                        instance = instances[active[j]]
                        # pre-assigned variables too (their predicted value is the pre-assigned one): the models may share variables
                        instance.set_variables_values(cpu_values[j], ignore_var_inds=True)
                        if log_per_iter:
                            partial_acc[j] = instance.get_partial_accuracy()
                            solved[j] = partial_acc[j] == 1.0
                        else:  # stops at the first violated constraint, partial_acc is only needed for the logs
                            solved[j] = instance.get_accuracy()
                elif any(changed):  # losses of the argmax assignments, all instances at once (final verdict: cpmpy)
                    hard = torch.nn.functional.one_hot(values - lb, D).to(generator_preds_onehot.dtype)
                    solved = solved_instances(hard, [instances[k] for k in active], loss_cache).tolist()
                prev_values = values
                if log_per_iter:
                    for j, k in enumerate(active):
                        logs[k]["per_iter"].append({"partial_accuracy": partial_acc[j], "var_change_rate": self.get_var_change_rate(
                            generator_preds_onehot[j, :n_vars[k]], one_hot_values[j, :n_vars[k]])})

            now = time.perf_counter()
            for k in active:
                logs[k]["time_share"] += (now - last) / len(active)
            last = now

            if BREAK_UPON_SOLVE and any(solved):
                if visualizer is not None:
                    time.sleep(5.0)
                for j, k in enumerate(active):
                    if solved[j]:
                        final[k] = generator_preds_onehot[j:j + 1]
                        logs[k].update(n_iters=iter_step, time_stop=now)
                keep = [j for j, s in enumerate(solved) if not s]
                if not keep:
                    break
                rows = torch.tensor(keep, device=self.device)
                generator_preds_onehot, prev_values, adj, var_inds, padding, domain_mask, domain_features = (
                    t[rows] for t in (generator_preds_onehot, prev_values, adj, var_inds, padding, domain_mask, domain_features))
                active, partial_acc = [active[j] for j in keep], [partial_acc[j] for j in keep]
                solved, loss_cache = [False] * len(keep), {}

            if visualizer is not None:
                visualizer.visualize_onehot(generator_preds_onehot[0]) #todo: [0] only works if dimension takes into account batch
                time.sleep(0.1)
                if visualize_attention:
                    attn_heads_first_layer = attns[0][0]
                    attn_heads_last_layer = attns[-1][0]
                    attn_first_layer_avg = torch.sum(attn_heads_first_layer, dim=0)/attn_heads_first_layer.shape[0]
                    attn_last_layer_avg = torch.sum(attn_heads_last_layer, dim=0)/attn_heads_last_layer.shape[0]
                    visualizer.visualize_attn(attn_first_layer_avg)
                    visualizer.visualize_attn(attn_last_layer_avg)
                    # attn_first_layer_avg = attn_heads_first_layer
                    # attn_last_layer_avg = attn_heads_last_layer
                    # visualizer.visualize_attn(attn_first_layer_avg)
                    # visualizer.visualize_attn(attn_last_layer_avg[0])
                    # visualizer.visualize_attn(attn_last_layer_avg[1])
                    # visualizer.visualize_attn(attn_last_layer_avg[2])

            # correct_instances = self.csp_task.acc_fn.get_per_instance_accuracy(generator_preds_onehot)
            one_hot_values = generator_preds_onehot

        now = time.perf_counter()
        for j, k in enumerate(active):
            if final[k] is None:  # not solved (or not checked): stopped at max_iters
                final[k] = generator_preds_onehot[j:j + 1]
                logs[k].update(n_iters=iter_step, time_stop=now)
        return final, logs
    
    def list_to_onehot(self, val_list: list | torch.Tensor, variables_mask: torch.Tensor | None = None, padding_mask: torch.Tensor | None = None):
        # Expects size (N_batches, N_vars)
        # TODO: Revisit for hetdom idea #2!
        # TODO: might need more error-proofing, to check that all values inside domain size, even with all the padding going on!
        if isinstance(val_list, list):
            val_list = torch.tensor(val_list)
        elif not isinstance(val_list, torch.Tensor):
            raise Exception("Invalid list type given to onehot converter for model: ", type(val_list))
        val_list = val_list.to(device=self.device)
        
        if variables_mask is None:
            # is zeros because when no mask specified, 
            # means that these are labels and we want to onehot-ify everything
            variables_mask = torch.zeros_like(val_list).bool().to(device=val_list.device)

        if padding_mask is None:
            # Then we assume there is no padding
            padding_mask = torch.zeros_like(val_list).bool().to(device=val_list.device)

        domain_min = min(i.domain_lb for i in self.instances)
        domain_max = max(i.domain_ub for i in self.instances)
        merged_domain_size = (domain_max - domain_min + 1)

        shifted_values = (val_list - domain_min)
        filtered_values = torch.where(variables_mask | padding_mask, torch.zeros_like(shifted_values).to(device=shifted_values.device), shifted_values)

        # one hot for het dom idea #2 here?!
        # would need extra object tracking domain "splits" in meta-domain 
        # (ex. mb idx of each start of subdomain, and idx of subdomain used by each variable? 
        # and i guess subdomains idx continue through instances? like if instances have 
        # different subdomains, in theory should concat more... but then 
        # would need to see how to merge all of that to avoid redundancies..?)

        # **--->** ex. maybe just take each filtered_value(? or even before shift/filter?) 
        # and add "offset" which wouold have to be saved? or simpler way to reuse domain_mask?
        # like for ex. for loop meta-domain[domain_mask == 1][val-local_minimum+1] = 1.0 ... as a manual one hot?
        one_hot_values = torch.nn.functional.one_hot(
            # normalize data to contain as many one-hot classes as values in domains combined,
            filtered_values,
            num_classes=merged_domain_size)

        # TODO: is this view necessary?
        one_hot_values = one_hot_values.view(one_hot_values.shape[0], -1, merged_domain_size)
        one_hot_values[variables_mask] = 0
        one_hot_values = one_hot_values.to(torch.float32)

        return one_hot_values

    def final_loss_variants(self, preds, instance: CPM_instance, log_loss=False):
        """
        Constraint loss (no regularizers) of the argmax-ed (hard one-hot) predictions preds (1, n_vars, D) of a single instance,
        for every loss_dim in (0, 1, 2) with use_nested_loss_dim=True, following the trainer's loss computation (log_loss: the
        hyperparameter, see _primitive_violation). Returns {loss_dim: float}.
        """
        losses = {}
        with torch.no_grad():
            # Same domain masking and argmax as instance.set_variables_onehot
            masked = preds + instance.get_domain_onehot_masks().to(preds.device)[:preds.shape[-2]]
            hard = torch.nn.functional.one_hot(masked.argmax(dim=-1), preds.shape[-1]).to(preds.dtype)
            batched = hard.unsqueeze(0)  # (B=1, A=1, n_vars, D)
            for ld in (0, 1, 2):
                packed = build_augmented_predictions_batched(batched, [instance], ld, True)
                loss = calculate_parallel_loss(packed, [instance], ld, log_loss=log_loss)
                X, P = split_augmented_predictions(packed, [instance])[0]
                loss = loss + calculate_sequential_loss(X, instance, ld, bool_probs=P, log_loss=log_loss).to(loss.device)
                losses[ld] = loss.item()
        return losses

    def get_var_change_rate(self, current_logits, previous_logits):
        # HET-DOM proofing necessary? or just need to give the filtered logits and it's ok?
        current_values = torch.argmax(current_logits, dim=-1) + 1
        old_values = torch.argmax(previous_logits, dim=-1) + 1
        
        changed = (current_values != old_values).sum()
        count = len(current_values.flatten())
        
        # With division by 0 safeguard for empty problems:
        return changed / count if count != 0 else 0

    def save_logs(self, logs, log_dir, name="logs.json"):
        log_dir = os.path.join(log_dir)
        os.makedirs(log_dir, exist_ok=True)

        with open(os.path.join(log_dir, name), "w") as f:
            json.dump(logs, f, indent=2)

    def solver_var(self, cpm_var):
        """
            Creates solver variable for cpmpy variable
            or returns from cache if previously created
        """
        return None

    def has_objective(self):
        return False


    def add(self, cpm_expr):
        self.instances.append(CPM_instance(cpm_expr))
        return self
    __add__ = add  # avoid redirect in superclass

#!/usr/bin/env python
#-*- coding:utf-8 -*-
##
## consformer.py
##
"""
"""
import itertools
import random
from typing import Optional, List
import warnings  # for stdout checking
import os
import time
import json
import wandb

import torch # TODO will probably need to move this to supported so import doesn't break other solvers
from torch.utils.data import DataLoader, TensorDataset
from ..consformer.model.consformer import build_consformer, build_trainer, get_arg_safe, get_hyperparameters
from ..exceptions import NotSupportedError

from .solver_interface import SolverInterface, SolverStatus, ExitStatus, Callback
from ..expressions.core import Expression, Comparison, Operator, BoolVal
from ..expressions.variables import _NumVarImpl, _IntVarImpl, _BoolVarImpl, NegBoolView, boolvar, intvar
from ..expressions.globalconstraints import GlobalConstraint
from ..transformations.get_variables import get_variables
from natsort import natsorted


class CPM_consformer(SolverInterface):

    supported_global_constraints = frozenset({"alldifferent"})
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
        self.constraints = []

        # initialise everything else and post the constraints/objective
        super().__init__(name="consformer", cpm_model=cpm_model)

    def supported(self):
        # TODO: import pytorch here, and check that ok / right version, etc.
        return True

    def solveAll(self, time_limit:Optional[float]=None, assumptions:Optional[List[_BoolVarImpl]]=None, solution_callback=None,
              hyperparams: dict = {}, model_path: str = "", max_iters: int = 200, per_instance_log: bool = False, visualizer=None, visualize_attention: bool = False, **kwargs):
        return self.solve(time_limit, assumptions, solution_callback, hyperparams, model_path, max_iters, per_instance_log, visualizer, visualize_attention, **kwargs)

    def solve(self, time_limit:Optional[float]=None, assumptions:Optional[List[_BoolVarImpl]]=None, solution_callback=None,
              hyperparams: dict = {}, model_path: str = "", max_iters: int = 200, per_instance_log: bool = False, visualizer=None, visualize_attention: bool = False, **kwargs):
        """
            Arguments:
                time_limit (float, optional):  maximum solve time in seconds 
                assumptions:    list of CPMpy Boolean variables (or their negation) that are assumed to be true.
                                For repeated solving, and/or for use with :func:`s.get_core() <get_core()>`: if the model is UNSAT,
                                get_core() returns a small subset of assumption variables that are unsat together.
                                Note: the or-tools interface is stateless, so you can incrementally call solve() with assumptions, but or-tools will always start from scratch...
                solution_callback (an `ort.CpSolverSolutionCallback` object):   CPMpy includes its own, namely `OrtSolutionCounter`. If you want to count all solutions, 
        """
        # TODO: mb add a verification in the consformer class that nb of vars is the same 
        #   to say that it's a valid model to load
        # (even better, eventually have metadata with pytorch binary file, that gives names of all vars
        # in the order of vector given to transformer!)
        # also write cpmpy version in case? ex. innate variable ordering might change

        if not model_path:
            print("model_path not specified, no model to load.")
            return False

        params = get_hyperparameters(self.domain_size, hyperparams)
        cons = build_consformer(params, model_path)
        if not self.is_compatible_model(cons):
            # TODO: print a warning and/or return an understandable status
            return False
        instance_log = []
        preds = self.model_predict(cons, max_iters, instance_log, log_per_instance=per_instance_log, visualizer=visualizer, visualize_attention=visualize_attention)
        self.set_variables_onehot(preds)
        has_sol = self.get_accuracy()
        if per_instance_log:
            wandb_test = wandb.init(
                entity="sigma-signup-polytechnique",
                project="consformer-new-constraints-per-instance",
                config=hyperparams,
                reinit=True,
            )
            wandb_test.config["architecture"] = "Transformer"
            for log_t in instance_log:
                wandb_test.log({
                    "partial_accuracy": log_t["partial_accuracy"],
                    "var_change_rate": log_t["var_change_rate"],
                })

        self.cpm_status = ExitStatus.FEASIBLE if has_sol else ExitStatus.UNKNOWN
        return has_sol
    
    # TODO: have a function to evaluate performance over dataset, to leverage
    #       parallelism and not need to call solve in a loop
    def evaluate(self, hyperparams: dict = {},
                 test_data_path_x: str = "", test_data_path_y: str = ""):
        raise NotImplementedError("Evaluation function not implemented for Consformer yet.")

    def train(self, train_data: torch.Tensor = torch.tensor([]), train_data_labels: torch.Tensor | None = None, 
              test_data: torch.Tensor = torch.tensor([]), test_data_labels: torch.Tensor | None = None,
              train_variable_mask: torch.Tensor | None = None, test_variable_mask: torch.Tensor | None = None, 
              hyperparams: dict = {}, model_save_path: str = "", train_log: bool = False):
        # TODO: eventually control where model weights are saved

        # TODO: document expected input type (train_data is a list of values, in the lexicographic order of variable names, etc.),
            # also. need to check dimensions to determine if there are batches or no? or just expect a 2d shape for data?
        # as well as documenting meaning of variable_mask

        # For heterogenous-domains vars., will have to decide between :
            # (1) interval going from min to max 
            #       (and will have to somehow penalize/filter out impossible vals)
            # (2) interval would become abstract,
            #       from 0 to D-1 where each value represents a possible value in domain of size D


        train_data = self.list_to_onehot(train_data, train_variable_mask)
        test_data = self.list_to_onehot(test_data, test_variable_mask)
        has_labels = (train_data_labels is not None) and (test_data_labels is not None)

        if has_labels:
            train_data_labels = self.list_to_onehot(train_data_labels)
            test_data_labels = self.list_to_onehot(test_data_labels)

        # is_input_train = train_data.sum(dim=-1, keepdim=True).int() == 0
        is_input_train = train_variable_mask
        N, L, embed = train_data.size()
        train_data = train_data.view(N, L, embed)
        is_input_train = is_input_train.view(N, L)

        constraint_graph = self.adjacency_matrix
        constraint_graph = constraint_graph.repeat(N, 1, 1)

        # is_input_test = test_data.sum(dim=-1, keepdim=True).int() == 0
        is_input_test = test_variable_mask
        N_test, L_test, _ = test_data.size()
        test_data = test_data.view(N_test, L_test, embed)
        is_input_test = is_input_test.view(N_test, L_test)

        constraint_graph_test = self.adjacency_matrix
        constraint_graph_test = constraint_graph_test.repeat(N_test, 1, 1)

        if has_labels:
            train_data_labels = train_data_labels.view(N, L, embed)
            test_data_labels = test_data_labels.view(N_test, L_test, embed)
            dataset_train = TensorDataset(train_data, train_data_labels, constraint_graph, is_input_train)
            dataset_test = TensorDataset(test_data, test_data_labels, constraint_graph_test, is_input_test)
        else:
            dataset_train = TensorDataset(train_data, constraint_graph, is_input_train)
            dataset_test = TensorDataset(test_data, constraint_graph_test, is_input_test)

        # TODO: this default should be taken from a same common place as the one in cpmpy/consformer/model/consformer.py
        #       to avoid potential problems if modified
        batch_size = get_arg_safe(hyperparams, "batch_size", 512)
        train_loader = DataLoader(dataset_train, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(dataset_test, batch_size=batch_size, shuffle=False)


        trainer = build_trainer(self.domain_size, train_loader, test_loader, args=hyperparams, 
                                model_save_path=model_save_path, solver=self, has_labels=has_labels, train_log=train_log)
        train_logs = trainer.train()

        self.save_logs(train_logs, model_save_path, "train_logs.json")

        has_sol = False
        self.cpm_status = ExitStatus.UNKNOWN
        return has_sol

    
    def is_compatible_model(self, model: torch.nn.Module):
        # TODO: verify that the problem and variables in self.var_list
        #       are compatible with pretrained model's dimensions
        return True

    def model_predict(self, model, max_iters, instance_log:list=[], log_per_instance:bool=False, visualizer=None, visualize_attention:bool=False):
        # TODO: this is still only for inference, test time (not adapted to batches)
        init_values = [var.value() for var in self.var_list]
        for i,var in enumerate(self.var_list):
            if var._value is None:
                init_values[i] = random.randrange(self.domain_lb, self.domain_ub+1)
                # TODO: mb var_inds should be set here depending on actual None variables?

        one_hot_values = self.list_to_onehot(torch.tensor(init_values).view(1, -1))
        
        # NOTE: useful treatement in `def evaluate_by_iters` for parallel prediction to come
        # x, y, constraint_graphs, is_input = trainer.csp_task.process_inputs(x_in.to(torch.float), y_in.to(torch.float))
        # x, y, constraint_graphs, is_input = x.to(device), y.to(device), constraint_graphs.to(device), is_input.to(
        #     device)

        # TODO: return earlier if get_accuracy() == True ? or could be a param of solver, with max_iters / potentially a max_time alternative
        for iter_step in range(1, max_iters + 1):
            # TODO: add "if self.get_accuracy(): break" ?
            # TODO: should var inds change depending on var subset that can be changed this iter??
            if visualize_attention:
                generator_preds_onehot, out_logits, attns = model(one_hot_values, self.adjacency_matrix.view(1, self.var_count, self.var_count), self.var_inds.view(1, self.var_count), log_attn=True)
            else:
                generator_preds_onehot, out_logits = model(one_hot_values, self.adjacency_matrix.view(1, self.var_count, self.var_count), self.var_inds.view(1, self.var_count))

            if log_per_instance:
                self.set_variables_onehot(generator_preds_onehot)
                instance_log.append({"partial_accuracy": self.get_partial_accuracy(), 
                                     "var_change_rate": self.get_var_change_rate(generator_preds_onehot, one_hot_values)})
            if visualizer is not None:
                visualizer.visualize_onehot(generator_preds_onehot[0]) #todo: [0] only works if dimension takes into account batch
                time.sleep(0.3)
                if visualize_attention:
                    attn_heads_first_layer = attns[0][0]
                    attn_heads_last_layer = attns[-1][0]
                    attn_first_layer_avg = torch.sum(attn_heads_first_layer, dim=0)/attn_heads_first_layer.shape[0]
                    attn_last_layer_avg = torch.sum(attn_heads_last_layer, dim=0)/attn_heads_last_layer.shape[0]
                    visualizer.visualize_attn(attn_first_layer_avg)
                    visualizer.visualize_attn(attn_last_layer_avg)
            # correct_instances = self.csp_task.acc_fn.get_per_instance_accuracy(generator_preds_onehot)
            one_hot_values = generator_preds_onehot

        return generator_preds_onehot
    
    def list_to_onehot(self, val_list: list | torch.Tensor, variables_mask: torch.Tensor | None = None):
        # Expects size (N_batches, N_vars)
        # TODO: might need more error-proofing, to check that values inside domain size?
        if isinstance(val_list, list):
            val_list = torch.tensor(val_list)
        elif not isinstance(val_list, torch.Tensor):
            raise Exception("Invalid list type given to onehot converter for model: ", type(val_list))
        
        if variables_mask is None:
            variables_mask = torch.zeros_like(val_list).bool()

        shifted_values = (val_list - self.domain_lb)
        filtered_values = torch.where(variables_mask, torch.zeros_like(shifted_values), shifted_values)

        one_hot_values = torch.nn.functional.one_hot(
            # normalize data to contain as many one-hot classes as values in domains combined,
            filtered_values,
            num_classes=self.domain_size)

        # TODO: is this view necessary?
        one_hot_values = one_hot_values.view(one_hot_values.shape[0], -1, self.domain_size)
        one_hot_values[variables_mask] = 0
        one_hot_values = one_hot_values.to(torch.float32)

        return one_hot_values

    
    def set_variables_onehot(self, onehot_values):
        values = torch.argmax(onehot_values, dim=-1) + 1
        for i,v in enumerate(values.flatten()):
            if self.var_inds[i]:
                self.var_list[i]._value = v.item()

    def get_accuracy(self):
        correct = True
        for c in self.constraints:
            # TODO: eventually find a better way of dealing with constant assignements,
            # if there is better than a == constraint with a constant
            if isinstance(c, Comparison) and isinstance(c.args[0], _NumVarImpl) \
                and (isinstance(c.args[1], int | float | bool)) and c.name == '==':
                continue
            correct &= c.value()

        return correct
    
    def get_partial_accuracy(self):
        corrects = 0
        count = 0
        for c in self.constraints:
            if isinstance(c, Comparison) and isinstance(c.args[0], _NumVarImpl) \
                and (isinstance(c.args[1], int | float | bool)) and c.name == '==':
                continue
            corrects += 1 if c.value() else 0
            count += 1
        
        # With division by 0 safeguard for empty problems:
        return corrects / count if count != 0 else 0

    def get_var_change_rate(self, current_logits, previous_logits):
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
        # add new user vars to the set
        # TODO: need to have a way to re-permutate vars, so that variable order
        # is always the same (would be set during training i guess)!! 
        # necessary for running the consformer
        self.var_list = list(get_variables(cpm_expr, collect=self.user_vars)) # mb returns ordered list?
        # TODO: check if there's a better way to order variables, when unnamed?!
        self.var_list = natsorted(self.var_list, key=lambda v: v.name)

        self.var_count = len(self.var_list)
        self.adjacency_matrix = torch.zeros(self.var_count, self.var_count, dtype=torch.int64)
        self.var_inds = torch.ones(self.var_count, dtype=torch.bool)

        # transform and post the constraints
        for con in self.transform(cpm_expr):
            self._post_constraint(con)

        # TODO: add different ideas to extend domain when there are heterogenous variable domains!
        self.domain_ub = max([var.ub for var in self.var_list])
        self.domain_lb = min([var.lb for var in self.var_list])
        self.domain_size = (self.domain_ub-self.domain_lb+1)

        return self
    __add__ = add  # avoid redirect in superclass

    def _post_constraint(self, cpm_expr):
        # TODO: are self.adjacency_matrix and self.var_inds compatible to extend to multiple batches?
        # base (Boolean) global constraints
        if isinstance(cpm_expr, GlobalConstraint) and cpm_expr.name == 'alldifferent':
                indexes = []
                for var in cpm_expr.args:
                    indexes.append(self.var_list.index(var))

                for i,j in itertools.combinations(indexes, 2):
                    self.adjacency_matrix[i][j] = 1
                    self.adjacency_matrix[j][i] = 1

        elif isinstance(cpm_expr, Comparison) \
            and isinstance(cpm_expr.args[0], _NumVarImpl) \
            and (isinstance(cpm_expr.args[1], int | float | bool)) \
            and cpm_expr.name == '==':
            
            lhs = cpm_expr.args[0]
            lhs._value = cpm_expr.args[1]
            idx = self.var_list.index(lhs)
            self.var_inds[idx] = 0 # Variable already has a constant value

        else:
            raise NotSupportedError(f"Consformer solver: Unsupported constraint {cpm_expr}")

        self.constraints.append(cpm_expr)


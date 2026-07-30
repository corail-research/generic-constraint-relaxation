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
import wandb

import torch # TODO: will probably need to move this to supported so import doesn't break other solvers
from torch.utils.data import DataLoader, TensorDataset, Subset
from ..consformer.model.consformer import build_consformer, build_trainer, get_arg_safe, get_hyperparameters
from ..consformer.instance import CPM_instance

from .solver_interface import SolverInterface, ExitStatus
from ..expressions.variables import _BoolVarImpl
from ..consformer.constants import BREAK_UPON_SOLVE

class CPM_consformer(SolverInterface):

    supported_global_constraints = frozenset({"alldifferent"})
    supported_reified_global_constraints = frozenset()        
    supported_constraints_loss = frozenset({"alldifferent", "!="})
    supported_constraints_filter_parall = frozenset({"alldifferent"})
    supported_constraints_adjacency_parall = frozenset({"!="})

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

        # initialise everything else and post the constraints/objective
        super().__init__(name="consformer", cpm_model=cpm_model)

    def supported(self):
        # TODO: import pytorch here, and check that ok / right version, etc.
        return True

    def solveAll(self, time_limit:Optional[float]=None, assumptions:Optional[List[_BoolVarImpl]]=None, solution_callback=None,
                 models: list = [], hyperparams: dict = {}, model_path: str = "", max_iters: int = 200,
                 per_instance_log: bool = False, visualizer=None, visualize_attention: bool = False, **kwargs):

        return self.solve(time_limit, assumptions, solution_callback, models, hyperparams, model_path, max_iters,
                          per_instance_log, visualizer, visualize_attention, **kwargs)

    def solve(self, time_limit:Optional[float]=None, assumptions:Optional[List[_BoolVarImpl]]=None, solution_callback=None,
              model=None, hyperparams: dict = {}, model_path: str = "", max_iters: int = 200,
              per_instance_log: bool = False, visualizer=None, visualize_attention: bool = False, **kwargs):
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

        if not model:
            print("cpmpy model not specified, no instance to load.")
            return False

        self += model.constraints
        instance = self.instances[-1]
        instance.initialize_cpm_model(instance.domain_size, instance.var_count)
        params = get_hyperparameters(instance.domain_size, hyperparams)
        cons = build_consformer(params, model_path)

        if not self.is_compatible_model(cons):
            # TODO: print a warning and/or return an understandable status
            return False

        instance_log = []
        preds = self.model_predict(cons, instance, max_iters, instance_log, log_per_instance=per_instance_log, visualizer=visualizer, visualize_attention=visualize_attention)
        instance.set_variables_onehot(preds)
        has_sol = instance.get_accuracy()

        if per_instance_log:
            wandb_test = wandb.init(
                entity="sigma-signup-polytechnique",
                project="consformer-dynamic-constraints-wip-per-instance",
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

    def train(self, models: list, data: torch.Tensor | None = None, data_labels: torch.Tensor | None = None, 
            #   test_data: torch.Tensor = torch.tensor([]), test_data_labels: torch.Tensor | None = None,
              variable_mask: torch.Tensor | None = None,# test_variable_mask: torch.Tensor | None = None, 
              hyperparams: dict = {}, model_save_path: str = "", train_log: bool = False):

        # TODO: this default should be taken from a same common place as the one in cpmpy/consformer/model/consformer.py
        #       to avoid potential problems if modified
        batch_size = get_arg_safe(hyperparams, "batch_size", 512)
        synthetic_dataset_size = get_arg_safe(hyperparams, "synthetic_dataset_size", 1024)
        train_prop = get_arg_safe(hyperparams, "train_proportion", 0.7)
        val_prop = get_arg_safe(hyperparams, "val_proportion", 0.3)

        # TODO: eventually control where model weights are saved

        # TODO: document expected input type (train_data is a list of values, in the lexicographic order of variable names, etc.),
            # also. need to check dimensions to determine if there are batches or no? or just expect a 2d shape for data?
        # as well as documenting meaning of variable_mask

        # For heterogenous-domains vars., will have to decide between :
            # (1) interval going from min to max 
            #       (and will have to somehow penalize/filter out impossible vals)
            # (2) interval would become abstract,
            #       from 0 to D-1 where each value represents a possible value in domain of size D

        for m in models:
            self += m.constraints
        
        # TODO: will have to be fixed when instances don't have the same domain_size, in case need max of all domains or other..
        # domain_size = max(i.domain_size for i in self.instances)
        domain_size = self.instances[0].domain_size
        domain_min = self.instances[0].domain_lb        
        max_var_count = max([i.var_count for i in self.instances])

        for instance in self.instances:
            instance.initialize_cpm_model(domain_size, max_var_count)

        if not self.is_instance_supported():
            raise Exception("Model instances are not supported by the solver.")
        

        # TODO: Confirm that train_data and train_variable_mask(/test) work whether
        #       everything is specified with "==" constraints, or only dataset, or both!
        #       (ex. proper combining of values and of var_mask with the per-instance instance.var_inds)
        is_static_model = len(models) == 1
        has_data = (data is not None)
        has_labels = (data_labels is not None)
        has_var_mask = (variable_mask is not None)

        if (has_labels or has_var_mask) and not has_data:
            raise Exception("Data labels or variable masks given to training, but no data.")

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
        if not is_static_model and has_data and len(models) != len(data):
            raise Exception(f"Number of cpmpy Models specified ({len(models)}) does not match length of data given to training ({len(data)}).")
            
        if has_data and not has_var_mask:
            # variable_mask = torch.ones_like(data)
            raise Exception(f"Specified a dataset without variable masks. The training procedure would not be able to tell which variables are modifiable.")

        if has_data and has_var_mask and len(data) != len(variable_mask):
            raise Exception(f"Size of variable masks given to training ({len(variable_mask)}) does not match size of data ({len(data)}).")

        if has_data and has_labels and len(data) != len(data_labels):
            raise Exception(f"Size of labels given to training ({len(data_labels)}) does not match size of data ({len(data)}).")
        
        if has_data and data.shape[-1] != domain_size:
            raise Exception(f"Mismatch between domain size inferred from cpmpy models ({domain_size}) and corresponding training data dimension ({data.shape[-1]}).")

        if has_data and data.shape[-2] != max_var_count:
            raise Exception(f"Mismatch between maximum sequence length inferred from cpmpy models ({max_var_count}) and corresponding training data dimension ({data.shape[-2]}).")

        # NOTE: At this point, we must have a onehot dataset specified by user with/without variable mask (if not, all is considered as variable)
        #       OR if dataset not specified by user, then is an empty data (all 0s in onehot) with all considered as variable through mask, of length batch_size        

        # TODO: make sure that the following view() are not necessary
        # N, L, embed = data.size()
        # data = data.view(N, L, embed)

        constraint_graph = torch.stack([i.global_adj_matrix for i in self.instances])
        # variable_mask = variable_mask.view(N, L)
        model_variable_mask = torch.stack([i.var_inds for i in self.instances])

        padding_mask = torch.zeros((len(self.instances), max_var_count), dtype=torch.bool)
        for idx, instance in enumerate(self.instances):
            padding_mask[idx][instance.var_count:] = 1

        # Generate synthetic data, which is empty and masked to enable random assignments during training
        if not has_data:
            # TODO: test if this logic actually works when specifying no data vs no labels vs only labels... and edge cases
            # also: is correct shape?
            dataset_size = synthetic_dataset_size if is_static_model else len(models)
            data = torch.full((dataset_size, max_var_count), domain_min, dtype=torch.long)    #, domain_size)) # TODO: not needed, because one hot called after right?
            variable_mask = torch.ones_like(data).bool()
        else:
            dataset_size = len(data)

        # A variable can be zero-ed out as a constant by the dataset,
        # or by the model's "==" constraints / padding for unequal sequence lengths,
        # therefore they must be combined
        variable_mask = variable_mask * model_variable_mask

        data[~model_variable_mask] = torch.stack([i.preassigned_vals for i in self.instances])[~model_variable_mask]
        data = self.list_to_onehot(data, variable_mask)# , domain_size # TODO: when we will have dynamic domains, inputting it might be necessary here

        if is_static_model:
            # TODO: check if necessary to bring back repeats 
            #       PROBABLY: the view is not actually changing anything? and so either need repeat, 
            #       or leave it like that and let broadcast take care of it
            
            model_variable_mask = model_variable_mask.view(1, max_var_count)
            # model_variable_mask = model_variable_mask.repeat(dataset_size, 1, 1)
            constraint_graph = constraint_graph.view(1, max_var_count, max_var_count)
            constraint_graph = constraint_graph.repeat(dataset_size, 1, 1)
        

        if has_data and has_labels:
            data_labels = self.list_to_onehot(data_labels)
            # data_labels = data_labels.view(N, L, embed)
            dataset = TensorDataset(data, data_labels, constraint_graph, variable_mask, padding_mask)
        else:
            dataset = TensorDataset(data, constraint_graph, variable_mask, padding_mask)

        cutoff = int(train_prop*len(dataset))
        val_cutoff = cutoff + int(val_prop*len(dataset))

        train_loader = DataLoader(Subset(dataset, range(0, cutoff)), batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(Subset(dataset, range(cutoff, val_cutoff)), batch_size=batch_size, shuffle=False)
        
        if is_static_model:
            # TODO: test that won't be a problem to have the same object. if so, then clone/deepcopy it.
            train_cpm_instances = self.instances
            test_cpm_instances = self.instances
        else:
            train_cpm_instances = self.instances[0:cutoff]
            test_cpm_instances = self.instances[cutoff:val_cutoff]

        # # i think this is not accurate anymore, seeing as we now generate synthetic 0s data for static problems without datasets
        # if len(train_loader) != len(train_cpm_instances) or len(test_loader) != len(test_cpm_instances):
        #     raise Exception("Length of cpm_models given does not match data. This should not be reached knowing previous checks!!")

        trainer = build_trainer(domain_size, train_loader, test_loader, args=hyperparams, model_save_path=model_save_path,
                                has_labels=has_labels, train_log=train_log, train_cpm_instances=train_cpm_instances, test_cpm_instances=test_cpm_instances)
        train_logs = trainer.train()

        self.save_logs(train_logs, model_save_path, "train_logs.json")

        has_sol = False
        self.cpm_status = ExitStatus.UNKNOWN
        return has_sol
    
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
        lbs = set([i.domain_lb for i in self.instances])
        ubs = set([i.domain_ub for i in self.instances])
        valid &= (len(lbs) == 1) and (len(ubs) == 1)

        # Supported constraints check
        constraint_types = set()
        for i in self.instances:
            constraint_types.union(i.constraint_types)

        valid &= len(constraint_types.difference(self.supported_constraints_loss)) == 0

        # TODO: will be used when parallelism is included:
        # len(constraint_types.difference(self.supported_constraints_filter_parall)) == 0 #?
        # len(constraint_types.difference(self.supported_constraints_adjacency_parall)) == 0 #?

        return valid

    def model_predict(self, model, instance: CPM_instance, max_iters, instance_log:list=[], log_per_instance:bool=False, visualizer=None, visualize_attention:bool=False):
        # TODO: this is still only for inference, test time (not adapted to batches)
        init_values = [var.value() for var in instance.var_list]
        for i,var in enumerate(instance.var_list):
            if var._value is None:
                init_values[i] = random.randrange(instance.domain_lb, instance.domain_ub+1)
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
            padding = torch.zeros((1, instance.var_count)).bool()
            if visualize_attention:
                generator_preds_onehot, out_logits, attns = model(one_hot_values, instance.global_adj_matrix.view(1, instance.var_count, instance.var_count), instance.var_inds.view(1, instance.var_count), log_attn=True, padding_mask=padding)
            else:
                generator_preds_onehot, out_logits = model(one_hot_values, instance.global_adj_matrix.view(1, instance.var_count, instance.var_count), instance.var_inds.view(1, instance.var_count), padding_mask=padding)

            if (log_per_instance or BREAK_UPON_SOLVE):
                partial_acc = instance.get_partial_accuracy()
                if log_per_instance:
                    instance.set_variables_onehot(generator_preds_onehot)
                    instance_log.append({"partial_accuracy": partial_acc, 
                                         "var_change_rate": self.get_var_change_rate(generator_preds_onehot, one_hot_values)})
                if BREAK_UPON_SOLVE and partial_acc == 1.0:
                    print(f"Solution found at iter {iter_step}.")
                    break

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

        return generator_preds_onehot
    
    def list_to_onehot(self, val_list: list | torch.Tensor, variables_mask: torch.Tensor | None = None):
        # Expects size (N_batches, N_vars)
        # TODO: might need more error-proofing, to check that values inside domain size?
        if isinstance(val_list, list):
            val_list = torch.tensor(val_list)
        elif not isinstance(val_list, torch.Tensor):
            raise Exception("Invalid list type given to onehot converter for model: ", type(val_list))
        
        if variables_mask is None:
            # is zeros because when no mask specified, 
            # means that these are labels and we want to onehot-ify everything
            variables_mask = torch.zeros_like(val_list).bool()

        # TODO: will have to be fixed when instances don't have the same domain_size, in case need max of all domains or other..
        # domain_size = max(i.domain_size for i in self.instances)
        domain_size = self.instances[0].domain_size
        domain_lb = self.instances[0].domain_lb

        shifted_values = (val_list - domain_lb)
        filtered_values = torch.where(variables_mask, torch.full_like(shifted_values, domain_lb), shifted_values)

        one_hot_values = torch.nn.functional.one_hot(
            # normalize data to contain as many one-hot classes as values in domains combined,
            filtered_values,
            num_classes=domain_size)

        # TODO: is this view necessary?
        one_hot_values = one_hot_values.view(one_hot_values.shape[0], -1, domain_size)
        one_hot_values[variables_mask] = 0
        one_hot_values = one_hot_values.to(torch.float32)

        return one_hot_values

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
        self.instances.append(CPM_instance(cpm_expr))
        return self
    __add__ = add  # avoid redirect in superclass

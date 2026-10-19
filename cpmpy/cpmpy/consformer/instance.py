#!/usr/bin/env python
#-*- coding:utf-8 -*-
##
## instance.py
##

import itertools
import torch
from ..exceptions import NotSupportedError
from ..transformations.normalize import toplevel_list

# from cpmpy.model import Model
from ..expressions.core import Comparison
from ..expressions.variables import _NumVarImpl, _BoolVarImpl
from ..expressions.globalconstraints import GlobalConstraint
from ..transformations.get_variables import get_variables
from natsort import natsorted

# TODO: clean this up in a common place eventually
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


DOMAIN_FEATURE_COUNT = 4
# TODO: think of a better name if needed?
class CPM_instance():

    def __init__(self, cpm_expr):
        self.cpm_expr = cpm_expr
        self.constraints = []
        self.user_vars = set()  # variables in the original (non-transformed) model
        self.constraint_types = set()
        self.adj_matrices = {}
        self.global_adj_matrix = torch.tensor([])
        self.mask_matrices = {} # for each constraint type, (nb_constraints_of_type x var_count), 
                                # boolean mask with all variables involved in constraint. 
                                # for fully-symmetric / order-agnostic constraints like alldifferent,
                                # this can help optimize loss matrix-based computation
        # add new user vars to the set
        # TODO: need to have a way to re-permutate vars, so that variable order
        # is always the same (would be set during training i guess)!! 
        # necessary for running the consformer
        self.var_list = list(get_variables(cpm_expr, collect=self.user_vars)) # mb returns ordered list?
        # TODO: check if there's a better way to order variables, when unnamed?!
        self.var_list = natsorted(self.var_list, key=lambda v: v.name)

        self.var_count = len(self.var_list)

        self.domain_ub = max([var.ub for var in self.var_list])
        self.domain_lb = min([var.lb for var in self.var_list])
        self.domain_ubs_list = [var.ub for var in self.var_list]
        self.domain_lbs_list = [var.lb for var in self.var_list]
        self.domain_size = (self.domain_ub-self.domain_lb+1)


    def initialize_cpm_model(self, merged_domain_min, merged_domain_size, max_var_count):
        # Idea #2 would need something more specific, like a list of domains_ubs / lbs? 
        # and then can build mask later by torch.stack zeros(X,Y,Z)[domain_idx_start:domain_idx_end+1(?)] etc...
        self.max_var_count = max_var_count
        self.merged_domain_size = merged_domain_size
        self.merged_domain_min = merged_domain_min
        cpm_expr = self.cpm_expr
        # self.adjacency_matrix = torch.zeros(self.var_count, self.var_count, dtype=torch.int64)
        self.var_inds = torch.ones(max_var_count, dtype=torch.bool)
        self.var_inds[self.var_count:] = 0
        self.preassigned_vals = torch.zeros((max_var_count,), dtype=torch.int64)
        self.preassigned_vals[:self.var_count] = torch.tensor(self.domain_lbs_list)

        # transform and post the constraints
        self.global_adj_matrix = torch.zeros(max_var_count, max_var_count, dtype=torch.int64)
        for con in toplevel_list(cpm_expr):
            self._process_constraint(con)

        # For debugging: view adjacency matrix as heatmap

        # import seaborn as sns
        # import matplotlib.pyplot as plt
        # sns.heatmap(self.adjacency_matrix.detach().numpy(), cmap="YlGnBu", annot=False)
        # plt.show()

        return self

    def _process_constraint(self, cons):
        # TODO: eventually, will need functions like "is_primitive(cpm_expr.args)" to deal with expressions
        cons_name = cons.name
        if not cons_name in self.constraint_types:
            self.constraint_types.add(cons_name)
            self.adj_matrices[cons_name] = torch.zeros(self.max_var_count, self.max_var_count, dtype=torch.int64)
            self.mask_matrices[cons_name] = torch.zeros(0, self.max_var_count, dtype=torch.int64)
            # self.mask_matrices[cons_name] = torch.zeros(self.max_var_count, dtype=torch.int64)


        # TODO: eventually, might be some more generic way of checking for constraints, like using 
        # list of "simple binary cons" and "filterable global cons", etc... to not have every single cons as an if statement,
        # ex. here alldifferent is filterable global cons and != below is simple binary cons
        # TODO: and also, might need to split alldiff and gcc if parallelizing one of them or optimizing precalc masks / gcc occurence values
        if isinstance(cons, GlobalConstraint) and (cons_name == 'alldifferent' or cons_name == 'gcc'):
            vars = get_variables(cons)
            indexes = []
            self.mask_matrices[cons_name] = torch.cat((self.mask_matrices[cons_name], torch.zeros(1, self.max_var_count, dtype=torch.int64)))
            for var in vars:
                idx = self.var_list.index(var)
                indexes.append(idx)
                self.mask_matrices[cons_name][-1][idx] = 1

            for i,j in itertools.combinations(indexes, 2):
                # TODO: for parallel versions of losses (with adj_mat, etc.)
                # for cons_name specific adj_mat, if non-symetric adj_mat loss like inequation, 
                # then could use fact that adj_mat doesn't have to be symetric! (ex. only set adj[i][j]==1 OR adj[j][i]==1, depending on the case)
                
                self.global_adj_matrix[i][j] = 1
                self.global_adj_matrix[j][i] = 1
                # NOTE: following code might become necessary if a feature is added
                #       giving model information differentiating constraint types in the adjacency matrix
                # self.adj_matrices[cons_name][i][j] = 1
                # self.adj_matrices[cons_name][j][i] = 1

        elif isinstance(cons, Comparison) and isinstance(cons.args[0], _NumVarImpl) \
            and (isinstance(cons.args[1], _NumVarImpl)) and cons_name in ('!=', '<=', '<', '>', '>='):
            
            lhs_idx = self.var_list.index(cons.args[0])
            rhs_idx = self.var_list.index(cons.args[1])

            # Constraint-specific adjacency matrix is not necessarily symmetric
            # like the global one, as some constraints like < are asymmetrical. 
            # Though other constraints like != are symmetrical, we still choose "lhs"
            # as the main variable w.l.o.g. to later avoid computing the loss twice.
            self.adj_matrices[cons_name][lhs_idx][rhs_idx] = 1
            self.global_adj_matrix[lhs_idx][rhs_idx] = 1
            self.global_adj_matrix[rhs_idx][lhs_idx] = 1

        # TODO: check original adj_mat for graph coloring 
        # "constraint graphs has diagonal values as true, we want to set them to zero when computing graph coloring accuracy"
        # adj_matrix = adj_mat & ~torch.eye(seq_len, seq_len, dtype=torch.bool,device=adj_mat.device).repeat(batch_size, 1, 1)
        # does this mean that my implementation is not equivalent? Should I zero-out

        elif isinstance(cons, Comparison) \
            and isinstance(cons.args[0], _NumVarImpl) \
            and (isinstance(cons.args[1], int | float | bool)) \
            and cons_name == '==':
            
            lhs = cons.args[0]
            lhs._value = cons.args[1]
            idx = self.var_list.index(lhs)
            self.var_inds[idx] = 0 # Variable already has a constant value
            # TODO: determine if this is necessary in the end, or if setting the constraint graph's ._value 
            #       is enough for training (**when no dataset specified)
            self.preassigned_vals[idx] = lhs._value

            # NOTE: For now, equality constraints setting a variable to a constant value are not added to constraint list,
            #       so as to not affect loss and accuracy metrics during training.
            return

        else:
            raise NotSupportedError(f"Consformer solver: Unsupported constraint {cons}")

        self.constraints.append(cons)


    # TODO: decide how to deal with accuracy and partial acc 
    #       duplicated here and in criterion
    def get_accuracy(self):
        correct = True
        for c in self.constraints:
            if isinstance(c, Comparison) and isinstance(c.args[0], _NumVarImpl) \
                and (isinstance(c.args[1], int | float | bool)) and c.name == '==':
                continue
            if not c.value():
                correct = False
                break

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
        
    def set_variables_onehot(self, onehot_values, ignore_var_inds=False):
        domain_mask = self.get_domain_onehot_masks()
        masked_onehot_values = onehot_values + domain_mask
        values = self.merged_domain_min + torch.argmax(masked_onehot_values, dim=-1)
        values = values.flatten()
        for i in range(self.var_count): 
            # Using var_vount avoids using padding values in the onehot predictions
            v = values[i]
            if ignore_var_inds or self.var_inds[i]:
                self.var_list[i]._value = v.item() #TODO: .item() is a slow fx, could cpmpy accept tensors?

    def get_domain_onehot_masks(self):#lbs, ubs, merged_lb, merged_ub):
        # Size (max_var_count * merged_domain_size)
        # --> later stacked = (n_instances * max_var_count * dom...)
        masks = torch.full((self.max_var_count, self.merged_domain_size), float('-inf'), dtype=torch.float)

        for i,(lb,ub) in enumerate(zip(self.domain_lbs_list, self.domain_ubs_list)):
            masks[i, (lb - self.merged_domain_min):(ub - self.merged_domain_min + 1)] = 0

        # To avoid nan outputs and gradient explosions, do not set domain masks for padding
        masks[self.var_count:] = 0

        return masks.to(device)

    def get_domain_features(self):
        metadata = torch.zeros((self.max_var_count, DOMAIN_FEATURE_COUNT), dtype=torch.float32)
        adjusted_domain_size = max(self.merged_domain_size - 1, 1)

        # TODO: test variations, like giving domain min / max directly as int (not normalized /mergedsize), etc...,
        #       and/or giving constrnt info? ex. degré du noeud aka nb de contraintes...
        for i, var in enumerate(self.var_list):
            lb, ub = self.domain_lbs_list[i], self.domain_ubs_list[i]
            metadata[i] = torch.tensor([
                (lb - self.merged_domain_min) / adjusted_domain_size,   # Domain minimum feature
                (ub - self.merged_domain_min) / adjusted_domain_size,   # Domain maximum
                # TODO: check if domain size useful, because always just = dom max - dom min features
                (ub - lb) / adjusted_domain_size,                       # Domain size
                float(isinstance(var, _BoolVarImpl)),                   # Boolean variable flag
            ])

        return metadata.to(device)

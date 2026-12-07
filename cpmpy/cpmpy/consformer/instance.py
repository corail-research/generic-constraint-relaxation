#!/usr/bin/env python
#-*- coding:utf-8 -*-
##
## instance.py
##

import itertools
import numbers
import torch
from natsort import natsorted

from ..exceptions import NotSupportedError
from ..transformations.normalize import toplevel_list

# from cpmpy.model import Model
from ..expressions.core import Comparison
from ..expressions.variables import _IntVarImpl, _NumVarImpl, _BoolVarImpl, NegBoolView
from ..expressions.globalconstraints import GlobalConstraint
from ..transformations.get_variables import get_variables
from .decompose import decompose_globals
from .constants import SEP_TOKENS, SEP_MARKERS


from ..transformations.cse import *
from ..transformations.normalize import *
from ..transformations.safening import *
from ..transformations.int2bool import *
from ..transformations.negation import *
from ..transformations.flatten_model import *
from ..transformations.reification import *
from ..transformations.comparison import *
from ..transformations.linearize import *
from ..transformations.to_cnf import *
from ..expressions.globalfunctions import *

from ..expressions.core import Comparison, Operator, Expression
from ..expressions.utils import is_true_cst, is_num
from ..expressions.globalfunctions import Multiplication


# TODO: clean this up in a common place eventually
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


DOMAIN_FEATURE_COUNT = 4 + int(SEP_TOKENS)  # + the separator kind (see constants.SEP_TOKENS)
# Binary constraint types (lhs op rhs): the primitives, which always have a relaxation. As top-level constraints, their loss is
# computed in parallel from edge lists (see CPM_instance.edges); as sub-expressions, they define boolean synthetic variables
# (operations of CPM_instance.builder_ops whose result is a column of P, the other operations giving rows of X).
BINARY_TYPES = frozenset({'!=', '<', '<=', '>', '>=', '==', 'and', 'or', '->'})
BOOL_OPS = ("and", "or", "->")  # binary types whose operands are literals (probabilities of being true), not distributions
# Global constraints kept whole, each with its dedicated relaxation (criterion.GLOBAL_LOSSES). EDIT HERE to choose: any other
# global constraint (including one removed from this set) is decomposed into primitives (see decompose.py).
UNDECOMPOSED_GLOBALS = frozenset({"alldifferent", "gcc"})
# Global functions kept whole, even nested: each is an operation of the builder (see CPM_instance._builder_op)
UNDECOMPOSED_FUNCTIONS = frozenset({"element"})


def assignment(cons):
    """
    (variable, value) if the top-level constraint cons fixes a variable, else None: x == constant (numpy constants included,
    floats only if integral), or a literal b / ~b, which is what cpmpy makes of b == 1 / b == 0 (see Expression.__eq__).
    """
    if isinstance(cons, NegBoolView):
        return cons._bv, 0
    if isinstance(cons, _BoolVarImpl):
        return cons, 1
    if (isinstance(cons, Comparison) and cons.name == '==' and isinstance(cons.args[0], _NumVarImpl)
            and not isinstance(cons.args[0], NegBoolView) and is_num(cons.args[1]) and int(cons.args[1]) == cons.args[1]):
        return cons.args[0], int(cons.args[1])
    return None


# TODO: think of a better name if needed?
class CPM_instance():

    def __init__(self, cpm_expr):
        self.base_cpm_expr = cpm_expr
        self.constraints = []
        self.user_vars = set()  # variables in the original (non-transformed) model
        self.constraint_types = set()
        # Binary constraints are stored as sparse edges (no dense N x N adjacency matrix per constraint type):
        self.edges = {}         # constraint type -> {(lhs_kind, rhs_kind): {"lhs", "rhs", "lneg", "rneg"}}, one entry per
                                # constrained pair (lhs op rhs), with 1D tensors of the same length E (one item per edge):
                                #   kind 0: operand is a row of the integer tensor (base var or non-boolean aux var)
                                #   kind 1: operand is a column of the boolean-probability tensor (boolean aux var)
                                #   kind 2: (rhs only) operand is a constant, "rhs" holds its value (as everywhere, see get_operand)
                                #   "lhs"/"rhs": row/column index local to the instance, "lneg"/"rneg": operand is a negated literal ~b
        self.base_global_adj_matrix = torch.tensor([])
        self.global_cons = {}   # global constraint type -> its constraints kept whole, grouped and precomputed once for the loss, see _add_global()
        # add new user vars to the set
        # TODO: need to have a way to re-permutate vars, so that variable order
        # is always the same (would be set during training i guess)!! 
        # necessary for running the consformer
        self.var_list = list(get_variables(self.base_cpm_expr, collect=self.user_vars)) # mb returns ordered list?
        # TODO: check if there's a better way to order variables, when unnamed?!
        self.var_list = natsorted(self.var_list, key=lambda v: v.name)

        self.var_count = len(self.var_list)

        self.domain_ub = max([var.ub for var in self.var_list])
        self.domain_lb = min([var.lb for var in self.var_list])
        self.domain_ubs_list = [var.ub for var in self.var_list]
        self.domain_lbs_list = [var.lb for var in self.var_list]
        self.domain_size = (self.domain_ub-self.domain_lb+1)

    def initialize_base_model(self, merged_domain_min, merged_domain_size, max_var_count):
        self.max_var_count = max_var_count
        self.merged_domain_size = merged_domain_size
        self.merged_domain_min = merged_domain_min
        self._domain_onehot_mask = None  # cache of get_domain_onehot_masks(), see onehot_to_values

    def initialize_augmented_model(self, aug_merged_domain_min, aug_merged_domain_size, aug_max_var_count):
        self.aug_max_var_count = aug_max_var_count
        self.aug_merged_domain_size = aug_merged_domain_size
        self.aug_merged_domain_min = aug_merged_domain_min

        # Packed layout + sparse edges, see _build_packed_layout() and build_augmented_predictions() in criterion.py
        self._build_packed_layout()
        self._edge_lists = {}
        self.edges = {}

        self.base_var_inds = torch.ones(self.max_var_count, dtype=torch.bool)
        self.base_var_inds[self.var_count:] = 0
        
        self.base_preassigned_vals = torch.zeros((self.max_var_count,), dtype=torch.int64)
        self.base_preassigned_vals[:self.var_count] = torch.tensor(self.domain_lbs_list)

        # transform and post the constraints
        # filled on the cpu, as it is written one element at a time (very slow on the gpu, the default device in main.py)
        self.base_global_adj_matrix = torch.zeros(self.max_var_count, self.max_var_count, dtype=torch.int64)
        adj_device = self.base_global_adj_matrix.device
        self.base_global_adj_matrix = self.base_global_adj_matrix.cpu()

        for con in toplevel_list(self.base_cpm_expr):
            self._process_base_constraint(con)
        self.base_global_adj_matrix = self.base_global_adj_matrix.to(adj_device)

        for con in toplevel_list(self.decomposed_cons):
            self._process_constraint(con)

        self._finalize_edges()
        self._finalize_globals()
        self._compile_builder_ops()

        # For debugging: view adjacency matrix as heatmap
        # import seaborn as sns
        # import matplotlib.pyplot as plt
        # sns.heatmap(self.adjacency_matrix.detach().numpy(), cmap="YlGnBu", annot=False)
        # plt.show()

        return self


    def _process_base_constraint(self, cons):
        vars = get_variables(cons)
        indexes = []

        # Base_var == K case (or a literal b / ~b), see assignment()
        fixed = assignment(cons)
        if fixed is not None:
            var, value = fixed
            var._value = bool(value) if isinstance(var, _BoolVarImpl) else value
            idx = self.get_expr_var_idx(var)
            self.base_var_inds[idx] = 0 # Variable already has a constant value
            # TODO: determine if this is necessary in the end, or if setting the constraint graph's ._value
            #       is enough for training (**when no dataset specified)
            self.base_preassigned_vals[idx] = value
            return

        # Unary constraints case
        if len(vars) <= 1:
            return

        # Save variable relationship for later model's RPE mask
        for var in vars:
            idx = self.get_expr_var_idx(var)
            indexes.append(idx)

        for i,j in itertools.combinations(indexes, 2):
            self.base_global_adj_matrix[i][j] = 1
            self.base_global_adj_matrix[j][i] = 1


    def _process_constraint(self, cons):
        is_supported = False

        fixed = assignment(cons)
        if fixed is not None:
            if not self.base_var_inds[self.int_row[fixed[0]]]:
                return  # pre-assigned (see _process_base_constraint): a fixed input of the network, without a loss
            # Only made by a decomposition (the model's own assignments are pre-assigned): x == K is kept below as an
            # == edge, a lone literal has no relaxation
            if isinstance(cons, _NumVarImpl):
                raise NotSupportedError(f"Consformer solver: literal {cons} left by a decomposition as a constraint, "
                                        f"its variable is not pre-assigned by the model")

        if not cons.name in self.constraint_types:
            self.constraint_types.add(cons.name)

        if isinstance(cons, GlobalConstraint):
            if cons.name not in UNDECOMPOSED_GLOBALS:
                raise NotSupportedError(f"Consformer solver: global constraint {cons} has no dedicated relaxation (see UNDECOMPOSED_GLOBALS)")
            self._add_global(cons)
            is_supported = True

        else:
            vars = [self.get_synthetic_var(v) if self.get_synthetic_var(v) is not None else v for v in cons.args]

            if (isinstance(cons, Comparison) and isinstance(vars[0], _NumVarImpl)
                    and (isinstance(vars[1], _NumVarImpl))) or (
                isinstance(cons, Operator) and isinstance(vars[0], _NumVarImpl)
                    and (isinstance(vars[1], _NumVarImpl)) and cons.name in ('and', 'or', '->')):
                
                # Constraint-specific edges are not necessarily symmetric like the global adjacency matrix,
                # as some constraints like < are asymmetrical. Negations (~b) are kept as flags, as get_synthetic_var maps ~b to b.
                lkind, lidx, lneg = self.get_operand(cons.args[0])
                rkind, ridx, rneg = self.get_operand(cons.args[1])
                self._add_edge(cons.name, lkind, rkind, lidx, ridx, lneg, rneg)
                is_supported = True

            elif (isinstance(cons, Comparison) and isinstance(vars[0], _NumVarImpl)
                    and (isinstance(vars[1], numbers.Integral)) and cons.name in ('==', '!=', '<=', '<', '>', '>=')): # or (
                # NOTE: a pre-assigned base_var == K never reaches here (filtered above), but expr == K does (ex. 5 - x == 3)
                #   isinstance(cons, Operator) and isinstance(vars[0], _NumVarImpl)
                #     and (isinstance(vars[1], int | bool)) and cons.name in ('and', 'or', '->')):
                self._check_onehot_constant(vars[1], f"constraint {cons}")
                lkind, lidx, lneg = self.get_operand(cons.args[0])
                rkind, ridx, rneg = self.get_operand(cons.args[1])
                self._add_edge(cons.name, lkind, rkind, lidx, ridx, lneg, rneg)
                is_supported = True

        if not is_supported:
            raise NotSupportedError(f"Consformer solver: Unsupported constraint {cons}")

        self.constraints.append(cons)

    def _add_global(self, cons):
        """
        Adds a global constraint to self.global_cons[cons.name], where the G constraints of a type are grouped, so that their
        loss is computed in one call (criterion.GLOBAL_LOSSES), turned into tensors by _finalize_globals():
          "rows": (total,) rows of X of their variables (base or non-boolean synthetic, repeated if repeated),
          "gid": (total,) index in [0, G) of the constraint of each of these rows,
          "const_counts": (G, D) number of constants of each value, counted like variables taking that value,
          "n_args": [G] number of arguments of each constraint, variables and constants (python list, stays on the cpu),
          gcc only: "targets" (G, D) number of occurrences of each value, "ignore" (G, D) values without a target.
        """
        lb, D = self.aug_merged_domain_min, self.aug_merged_domain_size
        g = self.global_cons.setdefault(cons.name, {"rows": [], "gid": [], "const_counts": [], "n_args": [], "targets": [], "ignore": []})
        k = len(g["const_counts"])
        const_counts = torch.zeros(D)
        scope = cons.args[0] if cons.name == 'gcc' else cons.args  # gcc(vars, vals, occ): only vars are variables
        g["n_args"].append(len(scope))
        for arg in scope:
            if not isinstance(arg, Expression):
                self._check_onehot_constant(arg, str(cons))
                const_counts[int(arg) - lb] += 1
                continue
            var = self.get_synthetic_var(arg)
            if var not in self.int_row:
                raise NotSupportedError(f"Consformer solver: {arg} of {cons} is a boolean synthetic variable, "
                                        f"which is not stored as a distribution (needed by this constraint)")
            g["rows"].append(self.int_row[var])
            g["gid"].append(k)
        g["const_counts"].append(const_counts)
        if cons.name == 'gcc':
            _, vals, occ = cons.args
            targets, ignore = torch.zeros(D), torch.ones(D, dtype=torch.bool)
            for v, o in zip(vals, occ):
                o = self._fixed_value(o)
                if isinstance(v, Expression) or isinstance(o, Expression):
                    raise NotSupportedError(f"Consformer solver: {cons} has variable values or occurrences")
                if v not in range(self.domain_lb, self.domain_ub + 1):
                    raise NotSupportedError(f"Consformer solver: invalid {cons}, value {v} out of the variables' domain")
                targets[v - lb], ignore[v - lb] = o, False
            g["targets"].append(targets)
            g["ignore"].append(ignore)

    def _fixed_value(self, arg):
        """The constant of a base variable fixed by the model (x == constant, see _process_base_constraint), else arg unchanged."""
        if isinstance(arg, _NumVarImpl) and not isinstance(arg, NegBoolView):
            row = self.int_row.get(arg, self.var_count)
            if row < self.var_count and not self.base_var_inds[row]:
                return int(self.base_preassigned_vals[row])
        return arg

    def _finalize_globals(self):
        for g in self.global_cons.values():
            g["rows"] = torch.tensor(g["rows"], dtype=torch.long)
            g["gid"] = torch.tensor(g["gid"], dtype=torch.long)
            for key in ("const_counts", "targets", "ignore"):
                g[key] = torch.stack(g[key]) if g[key] else None

    def _build_packed_layout(self):
        """
        Packed layout of the variables, used for the augmented predictions (see build_augmented_predictions):
          - integer tensor, one row per base variable and per non-boolean aux variable, each a distribution over the augmented domain
          - boolean tensor, one column per boolean aux variable, holding only P(var == 1) (P(var == 0) is 1 - P(var == 1))
        No padding to a common number of variables and no row per constant: constants are read from a shared one-hot.
        """
        self.int_row = {v: i for i, v in enumerate(self.var_list)}
        self.bool_col = {}
        n_int_rows = self.var_count
        for v in self.aux_var_list:
            if isinstance(v, _BoolVarImpl):
                self.bool_col[v] = len(self.bool_col)
            else:
                self.int_row[v] = n_int_rows
                n_int_rows += 1
        self.n_int_rows = n_int_rows
        self.n_bool_cols = len(self.bool_col)

    def get_operand(self, arg):
        """
        Locates an argument of a constraint/expression (variable, ~variable, sub-expression or constant) in the packed layout.
        Returns (kind, idx, negated): kind 0 -> row idx of the integer tensor, kind 1 -> column idx of the boolean tensor,
        kind 2 -> constant of value idx. Single convention for constants (edges, builder_ops): only criterion._edge_operand
        turns a value into its column of the augmented domain (checked once, here at init, by _check_onehot_constant).
        """
        if isinstance(arg, numbers.Integral):  # int, bool
            return 2, int(arg), False
        neg = isinstance(arg, NegBoolView)
        var = arg._bv if neg else arg
        if not isinstance(var, _NumVarImpl): # sub-expression: use its synthetic variable
            var = self.cse_map.get(var)
            assert var is not None, f"Expression {arg} has no synthetic variable"
            if isinstance(var, NegBoolView): # the cse map stores the canonical (positive) form of boolean expressions
                neg, var = not neg, var._bv
        if var in self.int_row:
            return 0, self.int_row[var], neg
        if var in self.bool_col:
            return 1, self.bool_col[var], neg
        raise Exception(f"Variable {var} (from {arg}) is not part of the instance's augmented variables.")

    def _check_onehot_constant(self, value, what):
        """A constant read as a one-hot distribution (operand of a comparison, argument of a global) must be in the augmented domain.
        Constants of sums / products are shifts or factors, not one-hot: they are not checked."""
        lb, D = self.aug_merged_domain_min, self.aug_merged_domain_size
        if not 0 <= int(value) - lb < D:
            raise NotSupportedError(f"Consformer solver: constant {value} of {what} is outside of the augmented domain [{lb}, {lb + D - 1}]")

    def _add_edge(self, name, lkind, rkind, lidx, ridx, lneg, rneg):
        # a dict is used as an ordered set: like the former adjacency matrices, a repeated constraint only counts once
        self._edge_lists.setdefault(name, {}).setdefault((lkind, rkind), {})[(lidx, ridx, bool(lneg), bool(rneg))] = None

    def _finalize_edges(self):
        self.edges = {}
        for name, groups in self._edge_lists.items():
            self.edges[name] = {}
            for key, edge_set in groups.items():
                lhs, rhs, lneg, rneg = zip(*edge_set)
                self.edges[name][key] = {
                    "lhs": torch.tensor(lhs, dtype=torch.long), "rhs": torch.tensor(rhs, dtype=torch.long),
                    "lneg": torch.tensor(lneg, dtype=torch.bool), "rneg": torch.tensor(rneg, dtype=torch.bool),
                }

    def _compile_builder_ops(self):
        """
        Compiles aux_vars_dag into tables of operations, for build_augmented_predictions_batched (criterion.py), with the same levels:
            self.builder_ops[level][(op, kinds)] = {"idx": (E, n) long, "neg": (E, n) bool, "out": (E,) long}
        op: 'neg', 'sum' (n >= 2 operands), 'sub', 'mul', 'element', a comparison, 'and', 'or' or '->'; kinds: kind of each operand, as in
        get_operand (0: row of the integer tensor, 1: column of the boolean tensor), or 2: constant, of value idx.
        out: row (integer operations) or column (BINARY_TYPES) of the synthetic variable.
        Unsupported expressions raise here, when the instance is initialized.
        """
        self.builder_ops = []
        for level in self.aux_vars_dag:
            groups = {}
            for var, expr in level:
                op, operands = self._builder_op(expr)
                is_bool = op in BINARY_TYPES
                if is_bool != (var in self.bool_col):
                    raise Exception(f"Synthetic variable {var} ({'boolean' if var in self.bool_col else 'integer'}) "
                                    f"is defined by a {'boolean' if is_bool else 'non-boolean'} expression: {expr}")
                if is_bool and op not in BOOL_OPS:  # comparisons read their constants as one-hot rows
                    for kind, value, _ in operands:
                        if kind == 2:
                            self._check_onehot_constant(value, f"expression {expr}")
                group = groups.setdefault((op, tuple(kind for kind, _, _ in operands)), {"idx": [], "neg": [], "out": []})
                group["idx"].append([idx for _, idx, _ in operands])
                group["neg"].append([bool(neg) for _, _, neg in operands])
                group["out"].append(self.bool_col[var] if is_bool else self.int_row[var])
            self.builder_ops.append({key: {"idx": torch.tensor(g["idx"], dtype=torch.long),
                                           "neg": torch.tensor(g["neg"], dtype=torch.bool),
                                           "out": torch.tensor(g["out"], dtype=torch.long)} for key, g in groups.items()})

    def _builder_op(self, expr):
        """(op, operands) of the expression defining a synthetic variable, operands as in get_operand (constants: (2, value, False)).
        Same cases as criterion._build_primitive (per-instance builder)."""
        if isinstance(expr, Element):  # operands: the items of the array, then the index
            arr, idx = expr.args
            return 'element', [self.get_operand(arg) for arg in (*arr, idx)]
        operands = []
        for arg in expr.args:
            if isinstance(arg, (list, tuple)) and len(arg) == 1:
                arg = arg[0]
            if isinstance(arg, (numbers.Integral, Expression)):  # constant, variable, ~variable or sub-expression
                operands.append(self.get_operand(arg))
            else:
                raise Exception(f"Error, argument inside primitive builder is None or unknown to cse_map. Expr: {arg}")
        name = expr.name
        if len(operands) == 1 and isinstance(expr, Operator) and name == '-':
            return 'neg', operands
        if len(operands) == 2:
            if isinstance(expr, Operator) and name in ('and', 'or', '->', 'sum', 'sub'):
                return name, operands
            if (isinstance(expr, Operator) and name == 'wsum' and len(expr.args[0]) == 1) or (isinstance(expr, Multiplication) and name == 'mul'):
                return 'mul', operands
            if isinstance(expr, Comparison) and name in ('<=', '<', '>=', '>', '==', '!='):
                return name, operands
        elif len(operands) > 2 and isinstance(expr, Operator) and name == 'sum':
            return 'sum', operands
        raise Exception(f"No known decomposition found synthetic var building. Expr: {expr}")

    def get_synthetic_var(self, var) -> _NumVarImpl:
        if isinstance(var, NegBoolView):
            return var._bv
        elif isinstance(var, _NumVarImpl):
            return var
        elif isinstance(var, Expression):
            v = self.cse_map.get(var)
            assert v is not None
            return v

    def get_expr_var_idx(self, var):
        var = self.get_synthetic_var(var)
        return self.aug_var_indices[var]

    def decompose_model(self, constraints):
        self.cse_map = CSEMap()
        decomposed_cons = toplevel_list(constraints)
        decomposed_cons = no_partial_functions(decomposed_cons, safen_toplevel={"div", "mod", "element"})
        # globals with a dedicated loss are kept whole, the others are decomposed
        decomposed_cons = decompose_globals(decomposed_cons, UNDECOMPOSED_GLOBALS | UNDECOMPOSED_FUNCTIONS, self.cse_map)
        # cpm_cons = decompose_linear(cpm_cons, supported={"alldifferent"}, csemap=self.cse)
        decomposed_cons = simplify_boolean(decomposed_cons) # why is this needed here? Also in flatten_constraint? # equiv to simplify=True after!
        self.decomposed_cons = [c for c in decomposed_cons if not is_true_cst(c)]  # trivially true constraints have no loss

        # for expr, var in self.cse_map.decomp_map.items():
        for expr in self.decomposed_cons:
            # if not isinstance(expr, (_NumVarImpl, _BoolVarImpl, _IntVarImpl)):
            #     continue
            #     # TODO: deal with skipped constraints!! I think any expression that implicitely creates a constraint is right now only ignored here, but could crash loss calculations i think?
            #     # EXAMPLE: sum() constraints!! should be packaged in flat_map, so mb add a check and make sure that in this edge case get_or_make_var is called on the root expression too?
            self.flatten_expr(expr, csemap=self.cse_map)  # expr_order could be used to make DAG computation quicker? (should be in order of levels no?) 
                                                                            # but OK to ignore, because csemap is populated in flatten_expr

        dag = self.build_aux_vars_dag(constraints, self.decomposed_cons)
        self.aux_var_list = [v for level in dag for v,_expr in level]
        
        self.aug_var_list = self.var_list + self.aux_var_list
        self.aug_var_indices = {v:i for i,v in enumerate(self.aug_var_list)}
        self.aug_domain_lb = min([var.lb for var in self.aug_var_list])
        self.aug_domain_ub = max([var.ub for var in self.aug_var_list])
        # self.aug_domain_ubs_list = [var.ub for var in self.aug_var_list]
        # self.aug_domain_lbs_list = [var.lb for var in self.aug_var_list]
        self.aug_domain_size = (self.aug_domain_ub-self.aug_domain_lb+1)
        self.aug_var_count = len(self.aug_var_list)


        # TODO: possible checks for later: no None vars/expressions, no duplicated expressions (probably OK with csemap), check if linear decomp vs tree better for some constraints! and have logic to deal with exception like cycles in dag, and MAYBE deal with element cons if possible, and make sure expressions decomposed are *actually* "builders" (ex. if -> not truly a builder! but will find out in loss...)

            # -- test this if see that simpler for elimination of free BV aux vars.
            # cpm_cons = only_implies(cpm_cons, csemap=self.cse)
            # -- is only_bv useful? or instead useful to have -> BV sometimes for simplicity?
            # decomposed_cons = only_bv_reifies(decomposed_cons, csemap=self.cse_map) # Normalize l'ordre de BV = expression et non l'inverse
            # cpm_cons = only_positive_bv(cpm_cons, ivar_map)
            # # cpm_cons = only_positive_coefficients(cpm_cons)
            # cpm_cons = push_down_negation(cpm_cons)
            # cpm_cons = simplify_boolean(cpm_cons) # why is this needed here? Also in flatten_constraint? # equiv to simplify=True after!
            # # cpm_cons = reify_rewrite(cpm_cons, supported=frozenset({"sum","wsum", "==", "and", "or"}), csemap=self.cse)
            # cpm_cons = linearize_constraint(cpm_cons, supported=frozenset({"sum","wsum", "==", "and", "or", "->"}), csemap=self.cse, reified=False)
            # cpm_cons = int2bool(cpm_cons, bb, encoding="direct")
            # cpm_cons = only_positive_coefficients(cpm_cons)
            # cpm_cons = to_cnf(cpm_cons, ivarmap=self.cse, encoding="direct")


    def flatten_expr(self, expr, csemap):
        # Check if at leaf node
        if expr is None or isinstance(expr, (_NumVarImpl, _BoolVarImpl, _IntVarImpl, int, float, bool)):
            return
            # return expr_order
        if isinstance(expr, NegBoolView):
            pass # TODO: determine how to treat
        # if isinstance(var, NegBoolView):
        #     pass # TODO: determine how to treat

        # list arguments (ex. gcc(vars, vals, occ), wsum(coefs, vars)) are flattened: each of their items is a sub-expression
        sub_exprs = []
        for arg in expr.args:
            if isinstance(arg, (list, tuple, np.ndarray)):
                sub_exprs.extend(arg)
            else:
                sub_exprs.append(arg)
        for sub_expr in sub_exprs:
            if ((sub_expr not in csemap.flat_map) and
                (not isinstance(sub_expr, (_NumVarImpl, _BoolVarImpl, _IntVarImpl, int, float, bool, np.integer, np.bool_)))):
                
                s_var, s_expr = csemap.get_or_make_var(sub_expr)
                if s_expr is None:
                    continue
                
                self.flatten_expr(s_expr.args[0], csemap)
                                                    # NOTE: args[0] is used here to get the actual expression, from EXPR == VAR
            else:
                # Skipping a sub-expression that is already in the flat_map or is a leaf node
                pass
        # expr_order.append(var)

        return
        # return expr_order


    def build_aux_vars_dag(self, constraints, decomposed_constraints):
        # Build a DAG of aux variables by LEVEL: each level holds the aux vars whose defining
        # expression only uses base vars and vars from previous levels (so a level can be computed in parallel).
        # Returns a list of levels, each a list of (aux_var, defining_expr).

        defined_vars = set(get_variables(constraints)) # Start with base vars

        # pending = {var: (expr, self.get_direct_var_dependencies(expr))
        #     # for m in (self.cse_map.flat_map, self.cse_map.decomp_map)
        #     for expr in constraints
        #     if isinstance(var, _NumVarImpl)}

        pending = {var: (expr, self.get_direct_var_dependencies(expr))
                for m in (self.cse_map.flat_map, self.cse_map.decomp_map)
                for expr, var in m.items()
                if isinstance(var, _NumVarImpl)}

        # TEMP CHECK:
        pass    # CHECK that no None in pending, including direct dependencies, and check that lists[] don't cause issues
                # 2nd check, that base_vars are put properly through direct deps. when they are the direct dep (hoping get_decomposition from cse map works well with them!)
        # TODO: deal with None if come, in theory should only be when a var is constant (if wasn't eliminated before), like BV = 0>=1 or IV==5!, but seeing as decomp and flat maps shhould only have "builder" constraints, shouldn't happen!
                # + try safe check: assert all vars in processed were actually aux variables, etc.

        dag = []
        while pending:
            level = [var for var, (_, deps) in pending.items() if deps <= defined_vars]

            if not level:
                raise Exception(f"Some variables seem un-definable (cycle or free aux var): {list(pending)}")
            dag.append([(var, pending.pop(var)[0]) for var in level])
            defined_vars.update(level)  # only visible to the next pass, so a level is internally independent

        self.aux_vars_dag = dag
        return dag

    def get_ordered_direct_var_dependencies(self, expr):
        deps = []
        for arg in expr.args:
            if isinstance(arg, (list, tuple, np.ndarray)):
                for sub_arg in arg:
                    if isinstance(sub_arg, Expression):
                        deps.append(sub_arg)
            elif isinstance(arg, Expression):
                deps.append(arg)

        # deps = [expr if isinstance(expr, (_NumVarImpl, _BoolVarImpl, _IntVarImpl)) 
        #         else (self.cse_map.get(expr) if self.cse_map.get(expr) is not None 
        #         # TODO: check this addition gor get_decomposition when IVs have IV dependencies?
        #         else self.cse_map.get_decomposition(expr))
        #         for expr in deps]

        # deps = [d for d in deps if isinstance(d, Expression)] # Remove constants from dependencies
        return [expr if isinstance(expr, (_NumVarImpl, _BoolVarImpl, _IntVarImpl)) 
                else self.cse_map.get(expr) for expr in deps]

    def get_direct_var_dependencies(self, expr):
        deps = self.get_ordered_direct_var_dependencies(expr)
        return {d._bv if isinstance(d, NegBoolView) else d for d in deps}

    # TODO: decide how to deal with accuracy and partial acc 
    #       duplicated here and in criterion
    def checked_constraints(self):
        """Constraints checked by the accuracies (lazily, for early exits): all the lossy ones, as the pre-assignments
        (x == constant, see _process_constraint) are never added to self.constraints."""
        return iter(self.constraints)

    def get_accuracy(self):
        """Whether the current values satisfy every checked constraint (stops at the first violated one)."""
        return all(c.value() for c in self.checked_constraints())

    def get_partial_accuracy(self):
        corrects = 0
        count = 0
        for c in self.checked_constraints():
            corrects += 1 if c.value() else 0
            count += 1

        # Nothing to check (empty model, or only pre-assignments): solved, as for get_accuracy
        return corrects / count if count != 0 else 1.0

    def onehot_to_values(self, onehot_values):
        """Values (flat tensor, on the device of onehot_values) of the argmax of the predictions, within each variable's domain."""
        # CHECK ALL CALLS, needs to be hetdom-proofed
        if self._domain_onehot_mask is None:  # constant per instance: built once (reset by initialize_base_model)
            with torch.inference_mode(False):  # a regular tensor, even if first built during inference (solver's model_predict)
                self._domain_onehot_mask = self.get_domain_onehot_masks()
        return (self.merged_domain_min + torch.argmax(onehot_values + self._domain_onehot_mask, dim=-1)).flatten()

    def set_variables_values(self, values, ignore_var_inds=False):
        """Sets the cpmpy variables to values (onehot_to_values), only those with base_var_inds set unless ignore_var_inds."""
        # Using var_count avoids using padding values in the onehot predictions, one device sync for all values
        for var, v, is_var in zip(self.var_list, values[:self.var_count].tolist(), self.base_var_inds.tolist()):
            if ignore_var_inds or is_var:
                # bool, not int: the value of b1 -> b2 is the value of b2, and cpmpy's all() (get_accuracy) rejects ints
                var._value = bool(v) if isinstance(var, _BoolVarImpl) else v

    def set_variables_onehot(self, onehot_values, ignore_var_inds=False):
        self.set_variables_values(self.onehot_to_values(onehot_values), ignore_var_inds)

    # This can be static fx, not instance? unless need version that takes variable idx instead of full domain info
    # and for Idea #2 will be different, would need to be created at the beginning when cutting up large domain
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
            ] + ([next((k + 1.0 for k, m in enumerate(SEP_MARKERS) if m in var.name), 0.0)] if SEP_TOKENS else []))  # separator kind (0: none)

        return metadata.to(device)

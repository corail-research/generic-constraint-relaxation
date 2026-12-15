"""
Decomposition of the global constraints and functions that have no dedicated relaxation into primitives.
Same role as cpmpy's decompose_in_tree, written for the consformer so that it does not depend on it (nor modifies it).
"""
import copy

import numpy as np

from cpmpy.expressions.core import BoolVal, Expression, Operator
from cpmpy.expressions.globalconstraints import GlobalConstraint
from cpmpy.expressions.globalfunctions import GlobalFunction
from cpmpy.expressions.python_builtins import all as cpm_all
from cpmpy.expressions.utils import is_true_cst
from cpmpy.expressions.variables import _NumVarImpl, cpm_array
from cpmpy.transformations.cse import CSEMap
from cpmpy.transformations.negation import recurse_negation


def decompose_globals(constraints, kept, csemap: CSEMap):
    """
    Decomposes, recursively, the globals of a list of top-level constraints (decompositions can contain globals themselves).
    kept: names of the globals with a dedicated relaxation. These are kept whole as top-level constraints only: a global nested
    in an expression (ex. b -> alldifferent(x)) is always decomposed, as its relaxation does not give it a truth value.
    Trivially true constraints are dropped. The decompositions of nested globals are stored in the csemap.
    """
    result = []
    for con in constraints:
        result.extend(_decompose_constraint(con, kept, csemap))
    return result


def _decompose_constraint(con, kept, csemap):
    """List of the constraints that replace a top-level constraint."""
    if is_true_cst(con):
        return []
    if not isinstance(con, Expression):  # a decomposition can contain python booleans
        return [BoolVal(bool(con))]

    if isinstance(con, GlobalConstraint) and con.name not in kept:
        exprs, defining = con.decompose_positive()
        return decompose_globals([*defining, *exprs], kept, csemap)

    if not isinstance(con, _NumVarImpl) and con.name == "->" and isinstance(con.args[1], GlobalConstraint):
        # the global is only implied: its decomposition in positive context is enough (often simpler)
        exprs, defining = con.args[1].decompose_positive()
        implied = [Operator("->", [con.args[0], cpm_all(exprs)])] if len(exprs) > 0 else []
        return decompose_globals([*defining, *implied], kept, csemap)

    defining = []
    if isinstance(con, GlobalConstraint):  # kept whole: only what is nested in its arguments is decomposed
        con = _with_args(con, _decompose_nested(con.args, kept, csemap, defining))
    else:
        con = _decompose_nested(con, kept, csemap, defining)
    return [con] + decompose_globals(defining, kept, csemap)


def _decompose_nested(expr, kept, csemap, defining):
    """
    Expression (or list, tuple, array of expressions) that replaces expr in another one: expr itself if there is nothing to
    decompose. The constraints that the decompositions need at the top level are added to the list defining, not decomposed.
    """
    if isinstance(expr, (list, tuple)):
        new = [_decompose_nested(e, kept, csemap, defining) for e in expr]
        return expr if _same_items(new, expr) else type(expr)(new)

    if isinstance(expr, np.ndarray):
        if expr.dtype != object:
            return expr
        new = [_decompose_nested(e, kept, csemap, defining) for e in expr.flat]
        return expr if _same_items(new, expr.flat) else cpm_array(new).reshape(expr.shape)

    if not isinstance(expr, Expression) or isinstance(expr, _NumVarImpl):
        return expr

    if isinstance(expr, GlobalConstraint) or (isinstance(expr, GlobalFunction) and expr.name not in kept):
        decomposition = csemap.get_decomposition(expr)
        if decomposition is not None:
            return decomposition

        parts, toplevel = expr.decompose()
        defining.extend(toplevel)
        decomposition = _decompose_nested(parts, kept, csemap, defining)
        if isinstance(expr, GlobalConstraint):  # decomposed into a list of constraints, else into one expression
            if len(decomposition) == 0:
                decomposition = BoolVal(True)
            else:
                decomposition = decomposition[0] if len(decomposition) == 1 else Operator("and", decomposition)
        if isinstance(decomposition, Expression):  # it can also be an int
            csemap.save_decomposition(expr, decomposition)
        return decomposition

    if expr.name == "not":  # of a global, or left by a decomposition
        return recurse_negation(_decompose_nested(expr.args[0], kept, csemap, defining))
    if not expr.has_subexpr():
        return expr
    return _with_args(expr, _decompose_nested(expr.args, kept, csemap, defining))


def _with_args(expr, args):
    """expr with new arguments: a copy, as the constraints of the cpmpy model must not be modified."""
    if args is expr.args:
        return expr
    expr = copy.copy(expr)
    expr.update_args(args)
    return expr


def _same_items(new, old):
    return all(n is o for n, o in zip(new, old))

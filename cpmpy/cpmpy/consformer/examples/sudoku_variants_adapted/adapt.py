"""
Model adapter: rewrites a cpmpy model's constraints into the subset the consformer supports (see LIMITATIONS.md),
keeping the same variables and the same solutions. Used by the adapted sudoku variants of this folder.
  - abs(e), e mod c, e div c (c constant)   -> Element(constant table, e - lb(e))        (exact lookup)
  - max/min                                 -> `max(X) == y` with y in X: y >= x for all x, and max(X) := y elsewhere;
                                               otherwise binary folds a + relu(b - a), relu by an Element table
  - wsum with several coefficients          -> plain sum of products c * x (no wsum)
  - boolean * integer                       -> Element([0, x], b) (cpmpy's decomposition adds an aux var to top-level
                                               constraints, which the consformer's cpmpy check, get_accuracy, cannot evaluate)
  - every global constraint (alldifferent too) is decomposed (consformer's decompose_globals, element and mul kept)
  - or with 3+ literals                     -> sum(literals) >= 1
  - and with 3+ literals inside an expr     -> sum(literals) == n ; top-level `c -> and(...)` split into implications
"""
import copy
from cpmpy.expressions.core import Expression, Operator, Comparison
from cpmpy.expressions.variables import _NumVarImpl
from cpmpy.expressions.globalfunctions import Abs, Maximum, Minimum, Modulo, Division, Element, Multiplication
from cpmpy.expressions.utils import is_num, get_bounds, is_any_list
from cpmpy.transformations.normalize import toplevel_list
from cpmpy.transformations.negation import recurse_negation
from cpmpy.transformations.cse import CSEMap
from cpmpy.consformer.decompose import decompose_globals


class Adapter:
    def __init__(self, decompose_alldiff=True):
        # mul is left to the consformer pipeline (decomposing it here would add new variables to the model)
        self.kept = {"element", "mul"} | (set() if decompose_alldiff else {"alldifferent"})
        self.subst = {}   # key of a max/min -> the variable equal to it
        self.stats = {}

    def _count(self, k):
        self.stats[k] = self.stats.get(k, 0) + 1

    @staticmethod
    def _key(f):
        return (f.name, tuple(id(a) for a in f.args))

    @staticmethod
    def _raw(name, args):
        """Operator without cpmpy's construction-time normalizations (wsum creation, merge of nested n-ary operators)."""
        op = Operator.__new__(Operator)
        Expression.__init__(op, name, tuple(args))
        return op

    def _table(self, e, f, what):
        lb, ub = get_bounds(e)
        self._count(what)
        return Element([int(f(v)) for v in range(lb, ub + 1)], e if lb == 0 else e - lb)

    def _fold(self, args, is_max):
        acc = args[0]
        for b in args[1:]:
            d = b - acc
            lb, ub = get_bounds(d)
            if (lb >= 0) if is_max else (ub <= 0):
                acc = b
            elif (ub <= 0) if is_max else (lb >= 0):
                pass
            else:
                acc = acc + self._table(d, (lambda v: max(v, 0)) if is_max else (lambda v: min(v, 0)), "max/min (relu table)")
        return acc

    def rw(self, e):
        if isinstance(e, (list, tuple)):
            return type(e)(self.rw(x) for x in e)
        if hasattr(e, "flat") and not isinstance(e, Expression):  # numpy / NDVarArray
            return [self.rw(x) for x in e.flat] if e.dtype == object else e
        if not isinstance(e, Expression) or isinstance(e, _NumVarImpl):
            return e
        if e.name == "not":
            self._count("not pushed down")
            return self.rw(recurse_negation(e.args[0]))
        if isinstance(e, (Maximum, Minimum)) and self._key(e) in self.subst:
            self._count("max/min substituted by its variable")
            return self.subst[self._key(e)]
        args = [self.rw(a) for a in e.args]
        if isinstance(e, Abs):
            return self._table(args[0], abs, "abs")
        if isinstance(e, Modulo) and is_num(args[1]):
            c = int(args[1]); return self._table(args[0], lambda v: v - c * int(v / c), "mod")
        if isinstance(e, Division) and is_num(args[1]):
            c = int(args[1]); return self._table(args[0], lambda v: int(v / c), "div")
        if isinstance(e, (Maximum, Minimum)):
            self._count("max/min fold")
            return self._fold(list(args), isinstance(e, Maximum))
        if isinstance(e, Multiplication) and not e.is_lhs_num:
            # boolean x integer: Element([0, x], b) with an integer 0/1 index (cpmpy's decomposition of b * x adds an aux var
            # to top-level constraints, which the consformer's cpmpy check cannot evaluate)
            for b, x in ((args[0], args[1]), (args[1], args[0])):
                if isinstance(b, Expression) and b.is_bool() and not (isinstance(x, Expression) and x.is_bool()):
                    self._count("bool * int -> Element([0, x], b)")
                    return Element([0, x], self._raw("sum", [b, 0]))
        if e.name == "wsum":
            ws, xs = args
            if sum(1 for w in ws if w not in (1, -1)) >= 1 and len(xs) > 1:
                self._count("wsum -> sum of products")
                terms = [x if w == 1 else (-x if w == -1 else Multiplication(w, x)) for w, x in zip(ws, xs)]
                return self._raw("sum", terms)
            return Operator("wsum", [list(ws), list(xs)])
        if e.name == "or" and len(args) > 2:
            self._count("or(3+) -> sum >= 1")
            return Comparison(">=", self._raw("sum", args), 1)
        if e.name == "and" and len(args) > 2:
            self._count("nested and(3+) -> sum == n")
            return Comparison("==", self._raw("sum", args), len(args))
        if all(a is b for a, b in zip(args, e.args)):
            return e
        e = copy.copy(e); e.update_args(args)
        return e

    def top(self, c):
        """Top-level constraint -> list of constraints (and split, c -> and(...) split into implications)."""
        if not isinstance(c, Expression):
            return [c]
        if c.name == "not":
            return self.top(recurse_negation(c.args[0]))
        if c.name == "and":
            return [x for a in c.args for x in self.top(a)]
        if c.name == "->" and isinstance(c.args[1], Expression) and c.args[1].name == "and":
            self._count("c -> and(...) split")
            return [x for a in c.args[1].args for x in self.top(Operator("->", [c.args[0], a]))]
        return [self.rw(c)]

    def adapt(self, constraints):
        cons = toplevel_list(constraints)
        out = []
        for c in cons:  # max(X) == y, y in X: y is the max (and is substituted for max(X) everywhere)
            if isinstance(c, Comparison) and c.name == "==":
                for f, v in ((c.args[0], c.args[1]), (c.args[1], c.args[0])):
                    if isinstance(f, (Maximum, Minimum)) and isinstance(v, _NumVarImpl) and any(v is a for a in f.args):
                        self.subst[self._key(f)] = v
                        self._count("max(X) == y -> y >= x")
                        out += [(v >= a) if isinstance(f, Maximum) else (v <= a) for a in f.args if a is not v]
                        break
                else:
                    out.append(c)
            else:
                out.append(c)
        # 1) functions rewritten (before the decomposition, which would make them free aux vars)
        out = [x for c in out for x in self.top(c)]
        # 2) remaining globals decomposed into primitives
        out = decompose_globals(toplevel_list(out), self.kept, CSEMap())
        # 3) what the decompositions produced (n-ary and/or, functions)
        return [x for c in toplevel_list(out) for x in self.top(c)]

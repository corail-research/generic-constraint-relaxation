"""
The problems of the benchmark: one function per problem, which returns (global constraint, list of primitive constraints).

How a problem is reduced, so that it has few solutions:
    - 8-10 variables, small domains, and a tight global (short horizon, few allowed tuples, ...);
    - primitives (!=, <, ...) that remove many assignments, but do not solve the problem without the global.
Rules for the primitives: base variables only (arithmetic would widen the augmented domain), every variable is in at least one of
them, and none of them is also in the decomposition of the global (the sequential loss would count it twice).
Targets: density of solutions < 1%, at most 10% of the solutions of the primitives satisfy the global, at least 10 solutions.

To add a problem: write its function, then add it to PROBLEMS (end of the file).
"""

import random

import cpmpy as cp
from cpmpy import boolvar, intvar
from cpmpy.expressions.globalconstraints import CumulativeOptional, NoOverlapOptional, Precedence, Reservoir, ReservoirOptional
from cpmpy.expressions.globalfunctions import NDElement, Power


# ------------------------------------------------------------------------------------------------------ globalconstraints.py

def all_different():
    x = intvar(0, 7, shape=8, name="x")
    return cp.AllDifferent(x), [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] < x[7]]

def all_different_neq():  # only dedicated: its decomposition would repeat the !=
    x = intvar(0, 7, shape=8, name="x")
    return cp.AllDifferent(x), [x[i] != x[(i + 1) % 8] for i in range(8)]

def all_different_more_values():  # 7 variables, 8 values
    x = intvar(0, 7, shape=8, name="x")
    return cp.AllDifferent(x[:7]), [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] < x[7]]

def all_different_except_n():
    x = intvar(0, 4, shape=8, name="x")
    return cp.AllDifferentExceptN(x, [2]), [x[i] != x[(i + 1) % 8] for i in range(8)]

def all_different_except_0():
    x = intvar(0, 4, shape=8, name="x")
    return cp.AllDifferentExcept0(x), [x[i] != x[(i + 1) % 8] for i in range(8)]

def all_equal():
    x = intvar(0, 4, shape=8, name="x")
    return cp.AllEqual(x[:4]), [x[0] != x[4], x[1] != x[5], x[2] != x[6], x[3] != x[7], x[4] < x[5], x[6] < x[7]]

def all_equal_except_n():
    x = intvar(0, 4, shape=8, name="x")
    return cp.AllEqualExceptN(x, [0]), [x[0] != x[1], x[2] != x[3], x[4] != x[5], x[6] != x[7]]

def circuit():
    x = intvar(0, 7, shape=8, name="x")
    return cp.Circuit(x), [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] < x[7]]

def inverse():
    x, y = intvar(0, 3, shape=4, name="x"), intvar(0, 3, shape=4, name="y")
    return cp.Inverse(x, y), [x[0] != x[1], x[2] != x[3], y[0] != y[1], y[2] != y[3]]

def table():  # 60 allowed tuples
    x = intvar(0, 4, shape=8, name="x")
    return cp.Table(x, table_rows()), [x[0] != x[1], x[2] != x[3], x[4] != x[5], x[6] != x[7]]

def short_table():  # same tuples, with one random value replaced by * in each
    x = intvar(0, 4, shape=8, name="x")
    rows = table_rows()
    star = random.Random(1)
    for row in rows:
        row[star.randrange(8)] = "*"
    return cp.ShortTable(x, rows), [x[0] != x[1], x[2] != x[3], x[4] != x[5], x[6] != x[7]]

def table_rows():  # they all satisfy x[0] != x[1], x[2] != x[3], ...
    rng, rows = random.Random(0), set()
    while len(rows) < 60:
        rows.add(tuple(v for _ in range(4) for v in rng.sample(range(5), 2)))
    return [list(row) for row in sorted(rows)]

def negative_table():  # all the tuples of x[0..3] are forbidden, except 10
    x = intvar(0, 3, shape=8, name="x")
    tuples = [[a, b, c, d] for a in range(4) for b in range(4) for c in range(4) for d in range(4)]
    allowed = random.Random(0).sample([t for t in tuples if t[0] != t[1] and t[1] != t[2] and t[2] != t[3]], 10)
    return cp.NegativeTable(x[:4], [t for t in tuples if t not in allowed]), [x[i] != x[(i + 1) % 8] for i in range(8)]

AUTOMATON = [("a", 0, "a"), ("a", 1, "b"), ("b", 1, "b"), ("b", 2, "c"), ("c", 2, "c"), ("c", 0, "a")]  # from a to c

def regular():
    x = intvar(0, 2, shape=9, name="x")
    return cp.Regular(x, AUTOMATON, "a", ["c"]), [x[0] != x[4], x[1] != x[5], x[2] != x[6], x[3] != x[7], x[4] != x[8]]

def mdd():  # AUTOMATON unrolled, with the states that are on a path from a to c in each layer
    x = intvar(0, 2, shape=9, name="x")
    layers = ["a", "ab", "abc", "abc", "abc", "abc", "abc", "abc", "bc", "c"]
    arcs = [(f"{s}{k}", v, f"{e}{k + 1}") for k in range(9) for s, v, e in AUTOMATON if s in layers[k] and e in layers[k + 1]]
    return cp.MDD(x, arcs), [x[0] != x[4], x[1] != x[5], x[2] != x[6], x[3] != x[7], x[4] != x[8]]

def if_then_else():
    x = intvar(0, 7, shape=8, name="x")
    return (cp.IfThenElse(x[0] < x[3], x[1] == x[4], x[2] == x[6]),
            [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] < x[7]])

def in_domain():
    x = intvar(0, 3, shape=8, name="x")
    return cp.InDomain(cp.sum(x), [5, 19]), [x[i] != x[(i + 1) % 8] for i in range(8)]

def xor():
    x = intvar(0, 7, shape=8, name="x")
    return (cp.Xor([x[0] == x[3], x[1] == x[4], x[2] == x[6], x[5] == x[7]]),
            [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] < x[7]])

def cumulative_scalar_demand():
    x = intvar(0, 4, shape=8, name="x")
    return (cp.Cumulative(list(x), [2, 1, 2, 1, 2, 1, 2, 1], demand=1, capacity=2),
            [x[i] != x[(i + 1) % 8] for i in range(8)])

def cumulative_list_of_demands():
    x = intvar(0, 7, shape=8, name="x")
    return (cp.Cumulative(list(x), [2, 1, 2, 1, 2, 1, 2, 1], demand=[1, 2, 1, 1, 1, 2, 1, 1], capacity=2),
            [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] < x[7]])

def cumulative_optional():
    s, p = intvar(0, 4, shape=5, name="s"), boolvar(shape=5, name="p")
    return (CumulativeOptional(list(s), [4, 3, 3, 3, 4], demand=[1, 2, 1, 2, 1], capacity=2, is_present=list(p)),
            [s[i] != s[(i + 1) % 5] for i in range(5)] + [p[0] | p[1], p[1] | p[2], p[2] | p[3], p[3] | p[4]])

def reservoir():
    x = intvar(0, 7, shape=8, name="x")
    return (Reservoir(list(x), [1, 1, -1, 1, -1, -1, 1, -1], 0, 1),
            [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] < x[7]])

def reservoir_optional():
    s, p = intvar(0, 4, shape=5, name="s"), boolvar(shape=5, name="p")
    return (ReservoirOptional(list(s), [-1, -1, 2, -1, 2], 0, 1, list(p)),
            [s[i] != s[(i + 1) % 5] for i in range(5)] + [p[0] | p[1], p[1] | p[2], p[2] | p[3], p[3] | p[4]])

def no_overlap():
    x = intvar(0, 7, shape=8, name="x")
    return cp.NoOverlap(list(x), [1, 1, 1, 1, 1, 1, 1, 2]), [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] < x[7]]

def no_overlap_optional():
    s, p = intvar(0, 4, shape=5, name="s"), boolvar(shape=5, name="p")
    return (NoOverlapOptional(list(s), [2, 2, 2, 2, 2], is_present=list(p)),
            [s[i] != s[(i + 1) % 5] for i in range(5)] + [p[0] | p[1], p[1] | p[2], p[2] | p[3], p[3] | p[4]])

def precedence():
    x = intvar(0, 3, shape=8, name="x")
    return Precedence(x, [0, 1, 2, 3]), [x[i] != x[(i + 1) % 8] for i in range(8)]

def gcc():
    x = intvar(0, 4, shape=8, name="x")
    return cp.GlobalCardinalityCount(x, [0, 1, 2, 3, 4], [2, 2, 2, 1, 1]), [x[i] != x[(i + 1) % 8] for i in range(8)]

def increasing():
    x = intvar(0, 4, shape=8, name="x")
    return cp.Increasing(x), [x[0] != x[1], x[2] <= x[6], x[4] != x[5], x[3] <= x[7]]

def decreasing():
    x = intvar(0, 4, shape=8, name="x")
    return cp.Decreasing(x), [x[0] != x[1], x[2] >= x[6], x[4] != x[5], x[3] >= x[7]]

def increasing_strict():
    x = intvar(0, 6, shape=8, name="x")
    return cp.IncreasingStrict(x[:5]), [x[0] != x[4], x[1] != x[3], x[2] != x[5], x[5] < x[6], x[6] < x[7]]

def decreasing_strict():
    x = intvar(0, 6, shape=8, name="x")
    return cp.DecreasingStrict(x[:5]), [x[0] != x[4], x[1] != x[3], x[2] != x[5], x[5] < x[6], x[6] < x[7]]

def lex_less():  # with x >= y on the first positions, x <lex y needs them to be equal
    x, y = intvar(0, 3, shape=4, name="x"), intvar(0, 3, shape=4, name="y")
    return cp.LexLess(x, y), [x[0] >= y[0], x[1] >= y[1], x[2] >= y[2], x[3] != y[3]]

def lex_less_eq():
    x, y = intvar(0, 3, shape=4, name="x"), intvar(0, 3, shape=4, name="y")
    return cp.LexLessEq(x, y), [x[0] >= y[0], x[1] >= y[1], x[2] >= y[2], x[3] != y[3]]

def lex_chain_less():
    x = intvar(0, 3, shape=(3, 3), name="x")
    return cp.LexChainLess(x.tolist()), [x[0, 0] >= x[1, 0], x[0, 1] >= x[1, 1], x[0, 2] != x[1, 2],
                                         x[1, 0] >= x[2, 0], x[1, 1] >= x[2, 1], x[1, 2] != x[2, 2]]

def lex_chain_less_eq():
    x = intvar(0, 3, shape=(3, 3), name="x")
    return cp.LexChainLessEq(x.tolist()), [x[0, 0] >= x[1, 0], x[0, 1] >= x[1, 1], x[0, 2] != x[1, 2],
                                           x[1, 0] >= x[2, 0], x[1, 1] >= x[2, 1], x[1, 2] != x[2, 2]]


# ------------------------------------------------------------------------------------- globalfunctions.py (in a comparison)

def count():
    x = intvar(0, 4, shape=8, name="x")
    return cp.Count(x, 2) == 4, [x[i] != x[(i + 1) % 8] for i in range(8)]

def among():
    x = intvar(0, 4, shape=8, name="x")
    return cp.Among(x, [1, 2]) == 7, [x[i] != x[(i + 1) % 8] for i in range(8)]

def n_value():
    x = intvar(0, 4, shape=8, name="x")
    return cp.NValue(x) == 2, [x[i] != x[(i + 1) % 8] for i in range(8)]

def n_value_except():
    x = intvar(0, 4, shape=8, name="x")
    return cp.NValueExcept(x, 0) == 1, [x[0] != x[1], x[2] != x[3], x[4] != x[5], x[6] != x[7]]

def element():
    x = intvar(0, 6, shape=8, name="x")
    return cp.Element(x[:7], x[7]) == 0, [x[0] < x[1], x[1] < x[2], x[2] < x[3], x[4] < x[5], x[5] < x[6], x[6] < x[7]]

def nd_element():
    x = intvar(0, 5, shape=8, name="x")
    return (NDElement(x[:6].reshape(2, 3), [x[6], x[7]]) == 3,
            [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] < x[7]])

def minimum():
    x = intvar(0, 4, shape=8, name="x")
    return cp.Minimum(x) == 2, [x[i] != x[(i + 1) % 8] for i in range(8)]

def maximum():
    x = intvar(0, 4, shape=8, name="x")
    return cp.Maximum(x) == 2, [x[i] != x[(i + 1) % 8] for i in range(8)]

def absolute():
    x = intvar(1, 8, shape=8, name="x")
    return cp.Abs(x[0] - x[7]) == 6, [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] != x[7]]

def multiplication():
    x = intvar(1, 8, shape=8, name="x")
    return x[0] * x[7] == 12, [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] != x[7]]

def division():
    x = intvar(1, 8, shape=8, name="x")
    return x[0] // x[7] == 3, [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] != x[7]]

def modulo():
    x = intvar(1, 8, shape=8, name="x")
    return x[7] % x[0] == 4, [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] != x[7]]

def power():
    x = intvar(1, 8, shape=8, name="x")
    return Power(x[0], 2) == x[7], [x[0] < x[1], x[1] < x[2], x[3] < x[4], x[4] < x[5], x[6] != x[7]]


# ----------------------------------------------------------------------------------------------------------------- problems

PROBLEMS = {
    "AllDifferent (dedicated)": all_different,
    "AllDifferent, != primitives (dedicated)": all_different_neq,
    "AllDifferent (decomposed)": all_different,
    "AllDifferent, more values (dedicated)": all_different_more_values,
    "AllDifferent, more values (decomposed)": all_different_more_values,
    "AllDifferentExceptN": all_different_except_n,
    "AllDifferentExcept0": all_different_except_0,
    "AllEqual": all_equal,
    "AllEqualExceptN": all_equal_except_n,
    "Circuit": circuit,
    "Inverse": inverse,
    "Table": table,
    "ShortTable": short_table,
    "NegativeTable": negative_table,
    "Regular": regular,
    "MDD": mdd,
    "IfThenElse": if_then_else,
    "InDomain": in_domain,
    "Xor": xor,
    "Cumulative (scalar demand)": cumulative_scalar_demand,
    "Cumulative (list of demands)": cumulative_list_of_demands,
    "CumulativeOptional": cumulative_optional,
    "Reservoir": reservoir,
    "ReservoirOptional": reservoir_optional,
    "NoOverlap": no_overlap,
    "NoOverlapOptional": no_overlap_optional,
    "Precedence": precedence,
    "GCC (dedicated)": gcc,
    "GCC (decomposed)": gcc,
    "Increasing": increasing,
    "Decreasing": decreasing,
    "IncreasingStrict": increasing_strict,
    "DecreasingStrict": decreasing_strict,
    "LexLess": lex_less,
    "LexLessEq": lex_less_eq,
    "LexChainLess": lex_chain_less,
    "LexChainLessEq": lex_chain_less_eq,
    "Count": count,
    "Among": among,
    "NValue": n_value,
    "NValueExcept": n_value_except,
    "Element": element,
    "NDElement": nd_element,
    "Minimum": minimum,
    "Maximum": maximum,
    "Abs": absolute,
    "Multiplication": multiplication,
    "Division": division,
    "Modulo": modulo,
    "Power": power,
}

# Problems whose alldifferent / gcc is decomposed, instead of kept whole with its dedicated loss
DECOMPOSED = {"AllDifferent (decomposed)", "AllDifferent, more values (decomposed)", "GCC (decomposed)"}

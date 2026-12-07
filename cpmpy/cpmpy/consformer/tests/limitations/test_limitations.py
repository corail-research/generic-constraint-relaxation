#!/usr/bin/env python
"""
Tests of the known limitations of the method, listed in LIMITATIONS.md. Each test checks the correct behaviour, so it fails
until its limitation is fixed (see tests/limitations/__init__.py).
Run with the whole suite: python cpmpy/consformer/test.py (from the cpmpy folder), skipped with --skip-limitations
Run alone (from the cpmpy folder): python -m unittest cpmpy.consformer.tests.limitations.test_limitations
"""

import unittest

from cpmpy import Model, intvar, boolvar
from cpmpy.consformer.tests.test_invariants import ZeroLossChecks, one_hot_solutions


def three_literal_clause_model():
    b = boolvar(shape=3, name="c")
    x = intvar(1, 3, shape=2, name="cx")
    return Model([b[0] | b[1] | b[2], x[0] != x[1]])


class TestThreeLiteralClause(ZeroLossChecks, unittest.TestCase):
    """LIMITATIONS.md, "Clauses with 3+ literals as constraints": the parallel loss keeps only the first two literals (valid
    solutions get a positive loss), and the sequential loss raises an assertion."""

    def test_solutions_have_zero_loss(self):
        """A clause with 3 literals as a top-level constraint (a | b | c): its solutions must have a loss of 0."""
        _, instance, sols = self.solved(three_literal_clause_model)
        self.assert_zero_loss(one_hot_solutions(sols, instance).unsqueeze(0), [instance], "a | b | c")


def out_of_array_index_model():
    x, i = intvar(0, 3, shape=4, name="ex"), intvar(0, 5, name="ei")
    return Model([x[i] == 2])


class TestElementIndexOutOfArray(ZeroLossChecks, unittest.TestCase):
    """LIMITATIONS.md, "Element with an index that can be out of the array": cpmpy makes the element safe with a free auxiliary
    variable, which cannot be computed from the other variables (error when the instance is initialized)."""

    def test_solutions_have_zero_loss(self):
        """An index with values out of the array (x[i], i in 0..5 and 4 items): the solutions must have a loss of 0."""
        _, instance, sols = self.solved(out_of_array_index_model)
        self.assert_zero_loss(one_hot_solutions(sols, instance).unsqueeze(0), [instance], "x[i] with i out of the array")


if __name__ == "__main__":
    unittest.main()

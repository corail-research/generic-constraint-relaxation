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


if __name__ == "__main__":
    unittest.main()

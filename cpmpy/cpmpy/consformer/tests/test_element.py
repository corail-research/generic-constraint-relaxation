#!/usr/bin/env python
"""
Tests of the "element" operation of the builder (CPM_instance._builder_op, criterion._element): items[index] is the mixture of the
items' distributions, weighted by the index's distribution, for every loss_dim and use_nested_loss_dim.
Its solutions and fractional invariants are also checked in test_invariants (case "element").
Run with the whole suite: python cpmpy/consformer/test.py (from the cpmpy folder)
Run alone (from the cpmpy folder): python -m unittest cpmpy.consformer.tests.test_element
"""

import itertools
import unittest

import torch

import cpmpy as cp
from cpmpy import Model, intvar, boolvar
from cpmpy.expressions.variables import cpm_array
from cpmpy.consformer.model.criterion import (_element, build_augmented_predictions, build_augmented_predictions_batched,
                                              split_augmented_predictions)
from cpmpy.consformer.test import initialized_instances
from cpmpy.consformer.tests.test_invariants import LOSS_DIMS, NESTED_LOSS_DIMS, masked_softmax, random_logits

# Their operands are built by other operations, which follow loss_dim when nested: not independent, unlike the enumeration
COUPLED_OPERANDS = ("expression_index", "reified_items")


def element_cases():
    """name -> model with one element (or nested ones). The array and the index share no variable, so the result is exact."""
    x, b = intvar(0, 2, shape=3, name="x"), boolvar(shape=2, name="b")
    neg, pos = intvar(-2, 1, shape=3, name="n"), intvar(1, 3, shape=3, name="p")
    i, j, k = intvar(0, 2, name="i"), intvar(0, 1, name="j"), intvar(1, 2, name="k")
    cases = {
        "variables": x[i] == 2,
        "list": cp.Element(list(x), i) == 2,
        "constants": cp.Element([3, 1, 0], i) == 1,
        "constant_array": cpm_array([3, 1, 0])[i] >= 1,
        "mixed_items": cp.Element([x[0], 1, x[2]], i) != 2,
        "negative_values": neg[i] < 0,
        "index_from_one": cp.Element(list(pos), k) == 2,
        "expression_item": cp.Element([x[0] + 1, x[1]], j) == 2,
        "expression_index": x[j + b[0]] == 1,
        "boolean_items": cp.Element(b, j) == 1,
        "negated_items": cp.Element([~b[0], b[1]], j) == 1,
        "reified_items": cp.Element([x[0] < x[1], x[2] == 2], j) == 1,
        "reified_element": b[0].implies(x[i] == 2),
        "nested_index": cp.Element(list(x), cp.Element([0, 1, 1], i)) == 1,
    }
    return {name: Model([con]) for name, con in cases.items()}


def exact_distributions(instance, probs):
    """{synthetic variable: (A, D) distribution} of the elements of the instance, by enumeration of all the assignments of its
    (independent) base variables, evaluated by cpmpy."""
    lb = instance.merged_domain_min
    elements = [(var, expr) for level in instance.aux_vars_dag for var, expr in level if expr.name == "element"]
    dists = {var: probs.new_zeros(probs.shape[0], instance.aug_merged_domain_size) for var, _ in elements}
    for values in itertools.product(*[range(v.lb, v.ub + 1) for v in instance.var_list]):
        weight = probs.new_ones(probs.shape[0])
        for row, (var, value) in enumerate(zip(instance.var_list, values)):
            var._value = bool(value) if var.is_bool() else value
            weight = weight * probs[:, row, value - lb]
        for var, expr in elements:
            dists[var][:, int(expr.value()) - instance.aug_merged_domain_min] += weight
    return dists


class TestElement(unittest.TestCase):

    def test_equals_enumeration(self):
        """Both builders, with all the cases in one batch (arrays of different sizes), against the exact distribution."""
        cases = element_cases()
        instances = initialized_instances(*cases.values())
        preds = [masked_softmax(random_logits(inst, 3, seed=s), inst) for s, inst in enumerate(instances)]
        exact = [exact_distributions(inst, p) for inst, p in zip(instances, preds)]
        for loss_dim in LOSS_DIMS:
            for nested in NESTED_LOSS_DIMS:
                batched = build_augmented_predictions_batched(preds, instances, loss_dim, nested)
                batched = split_augmented_predictions(batched, instances)
                for name, inst, p, dists, (X, _) in zip(cases, instances, preds, exact, batched):
                    if name in COUPLED_OPERANDS and nested and loss_dim != 2:
                        continue
                    self.assertTrue(dists)
                    X_ref, _ = build_augmented_predictions(p, inst, loss_dim, nested)
                    for var, dist in dists.items():
                        for builder, rows in (("batched", X), ("per_instance", X_ref)):
                            with self.subTest(case=name, builder=builder, loss_dim=loss_dim, use_nested_loss_dim=nested):
                                torch.testing.assert_close(rows[:, inst.int_row[var]], dist, rtol=0, atol=1e-12)

    def test_constraint_on_element_is_kept(self):
        """Element is not decomposed: x[i] == 2 would become IV == 2, which is skipped as if it were a pre-assignment."""
        x, i = intvar(0, 2, shape=3, name="x"), intvar(0, 2, name="i")
        instance = initialized_instances(Model([x[i] == 2]))[0]
        self.assertEqual([str(c) for c in instance.constraints], [str(x[i] == 2)])
        self.assertEqual(list(instance.edges), ["=="])

    def test_index_mass_outside_of_the_array_is_an_error(self):
        uniform = torch.full((1, 4), 0.25, dtype=torch.float64)
        with self.assertRaises(AssertionError):
            _element([uniform] * 3, uniform, 0)


if __name__ == "__main__":
    unittest.main()

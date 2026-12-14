#!/usr/bin/env python
"""
Tests of the "use_nested_loss_dim" hyperparameter (see criterion._joint_ld and _coupling_joint), and of the batched builder:
    A. False (default: probabilistic, weighted model counting) reproduces the synthetic variables frozen in
       test_data/golden_current.pt for every loss_dim, and True (t-norm of loss_dim inside expressions) only differs where it
       should. Top-level constraints always follow loss_dim, whatever use_nested_loss_dim.
       The golden was audited against the independent oracle below (plain python): its X / P are exact, and every loss it is
       still compared on equals the oracle rounded to float32 (it was saved with float32 losses, hence the 1e-6 tolerance).
       The losses of the ordered comparisons and boolean operators at loss_dim 0 / 1 follow the former spec (products):
       they are not compared any more. For the mixed case the current AllDifferent penalty is computed independently
       from the frozen rows, since that penalty changed after the fixture was recorded.
    B. Perturbing one loss_dim of a formula is detected by exactly the cells (constraint type, loss_dim, use_nested_loss_dim) using it.
    C. Both options match an independent python oracle, keep valid distributions, are exact on one-hot assignments,
       and have the expected invariants and gradients.
Run with the whole suite: python cpmpy/consformer/test.py (from the cpmpy folder)
Run alone (from the cpmpy folder): python -m unittest cpmpy.consformer.tests.test_coupling
Regenerate the golden file, ONLY with the code it must freeze: python -m cpmpy.consformer.tests.test_coupling --golden
"""

import functools
import itertools
import numbers
import operator
import os
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from cpmpy import Model, intvar, boolvar
from cpmpy.expressions.python_builtins import sum as cpm_sum
from cpmpy.expressions.variables import _NumVarImpl, NegBoolView
from cpmpy.consformer.model import criterion
from cpmpy.consformer.model.consformer import get_hyperparameters
from cpmpy.consformer.model.criterion import (build_augmented_predictions, calculate_parallel_loss, calculate_sequential_loss,
                                              _coupling_joint, _agreement, _joint_mass, _push_forward,
                                              build_augmented_predictions_batched, split_augmented_predictions,
                                              _sum_of_rows, _pairing_pushforward)
from cpmpy.consformer.test import (initialized_instances, mixed_constraints_model, bool_negation_model, single_type_model,
                                   COMPARISON_OPS, oracle_joint)

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "test_data", "golden_current.pt")
LOSS_DIMS = (0, 1, 2)
NESTED_LOSS_DIMS = (False, True)
BINARY_TYPES = ("!=", "==", "<", "<=", ">", ">=", "and", "or", "->")
SINGLE_TYPES = ("!=", "==", "<", "<=", ">", ">=", "or", "->")
COPIES = 3
TOL = 1e-6


def joint_ld(loss_dim, nested):
    return loss_dim if nested else 2


# ----------------------------------------------------------------------------------------------------------------- models

def gcol_model(n):
    c = intvar(1, 5, shape=n, name="node")
    return Model([c[i] != c[j] for i in range(n) for j in range(i) if (i * 7 + j * 3) % 4 == 0] + [c[0] == 3, 5 - c[1] == 3])


def builder_ops_model():
    """One synthetic variable per builder operation (sum, sub, neg, wsum, n-ary sum, reified comparisons, and/or/->).
    NOTE: x * y between two variables is not supported yet by CPM_instance.flatten_expr (unhashable NDVarArray)."""
    x = intvar(1, 3, shape=5, name="x")
    b = boolvar(shape=2, name="b")
    return Model([
        x[0] + x[1] <= x[2] + 2,
        x[0] - x[1] != x[2] - 2,
        -x[2] + x[3] != x[4],
        2 * x[3] < x[0] + x[1] + x[2],
        (x[0] == 2) + (x[1] == 2) + (x[2] == 2) <= 2,           # count([x0, x1, x2], 2) <= 2
        (x[0] < x[1]) | (x[2] != x[3]),
        ((x[0] == x[1]) & b[0]).implies(x[3] >= x[4]),
        (x[1] > x[2]) == b[1],
    ])


def bool_sum_model(n):
    """Sums with boolean synthetic operands (reified comparisons), which the batched builder sums as 2-value rows: an n-ary sum
    of booleans, booleans with an integer variable and a constant, and two booleans."""
    x = intvar(1, 4, shape=n, name="x")
    return Model([
        cpm_sum([x[i] == 2 for i in range(n)]) == 2,    # count(x, 2) == 2
        (x[0] == 1) + x[1] + 1 <= 4,
        (x[1] < x[2]) + (x[3] != 3) >= 1,
    ])


def golden_cases():
    """name -> models initialized together (shared merged/augmented domains)."""
    cases = {
        "gcol": [gcol_model(n) for n in (6, 8, 7)],
        "mixed": [mixed_constraints_model(n) for n in (4, 5, 6)],
        "bool_negation": [bool_negation_model(), bool_negation_model()],
        "builder_ops": [builder_ops_model()],
    }
    cases.update({f"single_{t}": [single_type_model(t, n) for n in (5, 6)] for t in SINGLE_TYPES})
    return cases


def oracle_cases():
    """Cases without global constraints (the oracle covers the binary constraints)."""
    cases = {k: v for k, v in golden_cases().items() if k != "mixed"}
    cases["mixed_no_alldiff"] = [mixed_constraints_model(n, with_alldifferent=False) for n in (4, 5, 6)]
    cases["bool_sum"] = [bool_sum_model(n) for n in (4, 5)]
    return cases


def seeded_predictions(instance, seed, dtype=torch.float64):
    """Fractional predictions (COPIES, max_var_count, merged_domain_size), restricted to each variable's domain, device independent."""
    g = torch.Generator().manual_seed(seed)
    logits = 3 * torch.randn(COPIES, instance.max_var_count, instance.merged_domain_size, generator=g, dtype=dtype, device="cpu")
    masks = instance.get_domain_onehot_masks().cpu().to(dtype)
    return torch.softmax(logits + masks, dim=-1).to(torch.get_default_device())


@functools.lru_cache(maxsize=None)
def prepared(name):
    """Instances and predictions of a case (built once: decomposition is the slow part)."""
    models = {**golden_cases(), **oracle_cases()}[name]
    instances = initialized_instances(*models)
    return instances, [seeded_predictions(inst, 17 * i + 5) for i, inst in enumerate(instances)]


def nld(nested):
    """Keyword argument use_nested_loss_dim: none if nested is None (the functions' default is used)."""
    return {} if nested is None else {"use_nested_loss_dim": nested}


def aug(name, loss_dim=2, nested=None):
    instances, preds = prepared(name)
    return [build_augmented_predictions(p, inst, loss_dim, **nld(nested)) for p, inst in zip(preds, instances)]


def sequential_loss(aug_preds, instances, loss_dim):
    """Every constraint computed one at a time by calculate_sequential_loss (parallel types included)."""
    with patch.object(criterion, "PARALLELIZABLE_CONSTRAINTS_ADJ", set()):
        return sum(calculate_sequential_loss(X, inst, loss_dim, bool_probs=P).item()
                   for (X, P), inst in zip(aug_preds, instances))


def loss_breakdown(aug_preds, instances, loss_dim):
    """Parallel loss per binary constraint type, sequential loss of every constraint, and globals only."""
    out = {"parallel": {}}
    for t in BINARY_TYPES:
        with patch.object(criterion, "PARALLELIZABLE_CONSTRAINTS_ADJ", {t}):
            out["parallel"][t] = calculate_parallel_loss(aug_preds, instances, loss_dim).item()
    out["sequential"] = sequential_loss(aug_preds, instances, loss_dim)
    out["globals"] = sum(calculate_sequential_loss(X, inst, loss_dim, bool_probs=P).item()
                         for (X, P), inst in zip(aug_preds, instances))
    return out


def generate_golden():
    golden = {}
    for name in golden_cases():
        instances, _ = prepared(name)
        aug_preds = aug(name)
        golden[name] = {"X": [X.cpu() for X, _ in aug_preds], "P": [P.cpu() for _, P in aug_preds],
                        "loss": {ld: loss_breakdown(aug_preds, instances, ld) for ld in LOSS_DIMS}}
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    torch.save(golden, GOLDEN_PATH)
    print(f"Golden file written: {GOLDEN_PATH}")


# ----------------------------------------------------------------------------------------------------------------- oracle
# Plain python, from the definitions: couplings by quantile pairing (never the H-volume of criterion._coupling_joint),
# expressions evaluated on the cpmpy expression tree (never the CSE / builder of the instance).

T_NORMS = {0: min, 1: lambda a, b: max(a + b - 1, 0.0), 2: operator.mul}


def combine(da, db, f, ld):
    """Distribution {value: prob} of f(A, B), A ~ da, B ~ db coupled following ld."""
    va, vb = sorted(da), sorted(db)
    out = {}
    for (i, j), m in oracle_joint([da[v] for v in va], [db[v] for v in vb], ld).items():
        w = f(va[i], vb[j])
        out[w] = out.get(w, 0.0) + m
    return out


def oracle_dist(expr, base, ld):
    """Distribution {value: prob} of an expression, base: var -> {value: prob}, every operation coupled following ld."""
    if isinstance(expr, numbers.Integral):
        return {int(expr): 1.0}
    if isinstance(expr, NegBoolView):
        return {1 - v: p for v, p in oracle_dist(expr._bv, base, ld).items()}
    if isinstance(expr, _NumVarImpl):
        return base[expr]
    if expr.name == "-":
        return {-v: p for v, p in oracle_dist(expr.args[0], base, ld).items()}
    if expr.name == "wsum":
        terms = [combine({c: 1.0}, oracle_dist(x, base, ld), operator.mul, ld) for c, x in zip(*expr.args)]
    elif expr.name in ("sum", "sub", "mul"):
        terms = [oracle_dist(a, base, ld) for a in expr.args]
    else:
        p = oracle_truth(expr, base, ld, ld)
        return {0: 1 - p, 1: p}
    f = {"sub": operator.sub, "mul": operator.mul}.get(expr.name, operator.add)
    return functools.reduce(lambda x, y: combine(x, y, f, ld), terms)


def oracle_truth(expr, base, ld, top_ld):
    """P(expr is true): its operands (sub-expressions) built with every operation coupled following ld, and the operation
    of expr itself (comparison or boolean operator) following top_ld."""
    dl, dr = (oracle_dist(a, base, ld) for a in expr.args)
    if expr.name in ("==", "!="):
        agreement = sum(T_NORMS[top_ld](dl.get(v, 0.0), dr.get(v, 0.0)) for v in set(dl) | set(dr))
        return agreement if expr.name == "==" else 1 - agreement
    if expr.name == "->":  # a -> b is ~a | b: its literals ~a and b are coupled
        dl, f = {1 - v: p for v, p in dl.items()}, (lambda u, v: bool(u or v))
    else:
        f = {**COMPARISON_OPS, "and": lambda u, v: bool(u and v), "or": lambda u, v: bool(u or v)}[expr.name]
    return combine(dl, dr, f, top_ld).get(True, 0.0)


def base_dists(instance, preds, a):
    lb = instance.merged_domain_min
    return {var: {lb + k: p for k, p in enumerate(preds[a, row].tolist())} for row, var in enumerate(instance.var_list)}


def mixed_alldifferent_reference(instances, frozen_rows):
    """mixed_constraints_model applies AllDifferent to the last three base variables.
    There are more values than operands, so a value may be unused (ee3f1b3)."""
    penalty = 0.0
    for inst, rows in zip(instances, frozen_rows):
        for assignment in rows.tolist():
            for column in zip(*assignment[inst.var_count - 3:inst.var_count]):
                count = sum(column)
                penalty += max(0.0, count - 1) + count * abs(1 - count)
    return penalty


@functools.lru_cache(maxsize=None)
def oracle_value(name, loss_dim, nested):
    instances, preds = prepared(name)
    return sum(1 - oracle_truth(cons, base_dists(inst, p, a), joint_ld(loss_dim, nested), loss_dim)
               for inst, p in zip(instances, preds) for a in range(COPIES) for cons in inst.constraints)


def cell_error(name, loss_dim, nested):
    """Largest gap between the parallel / sequential losses and the oracle, for a case without global constraints."""
    instances, _ = prepared(name)
    aug_preds = aug(name, loss_dim, nested)
    oracle = oracle_value(name, loss_dim, nested)
    parallel = calculate_parallel_loss(aug_preds, instances, loss_dim).item()
    return max(abs(parallel - oracle), abs(sequential_loss(aug_preds, instances, loss_dim) - oracle))


def random_dists(*shape, zeros=0.25, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = 3 * torch.randn(*shape, generator=g, dtype=torch.float64, device="cpu")
    logits[torch.rand(*shape, generator=g, device="cpu") < zeros] = float("-inf")
    logits[..., 0] = torch.where(torch.isinf(logits[..., 0]), torch.zeros_like(logits[..., 0]), logits[..., 0])
    return torch.softmax(logits, dim=-1).to(torch.get_default_device())


# ------------------------------------------------------------------------------------------------------------------ tests

class TestCouplingPreservesCurrentBehaviour(unittest.TestCase):
    """A. The default and False options give the frozen values; True only changes what it should."""

    @classmethod
    def setUpClass(cls):
        cls.golden = torch.load(GOLDEN_PATH, weights_only=True)

    def assert_matches_golden(self, name, loss_dim, nested, types=BINARY_TYPES, tensors=True):
        instances, _ = prepared(name)
        aug_preds = aug(name, loss_dim, nested)
        golden = self.golden[name]
        if tensors:
            for (X, P), gX, gP in zip(aug_preds, golden["X"], golden["P"]):
                torch.testing.assert_close(X.cpu(), gX, rtol=0, atol=1e-12)
                torch.testing.assert_close(P.cpu(), gP, rtol=0, atol=1e-12)
        out, ref = loss_breakdown(aug_preds, instances, loss_dim), golden["loss"][loss_dim]
        if name == "mixed":
            # Keep the frozen binary contribution and replace only the old global penalty.
            expected = mixed_alldifferent_reference(instances, golden["X"])
            ref = dict(ref, globals=expected, sequential=ref["sequential"] - ref["globals"] + expected)
        for t in types:
            self.assertAlmostEqual(out["parallel"][t], ref["parallel"][t], delta=TOL * max(1.0, abs(ref["parallel"][t])), msg=t)
        for key in ("sequential", "globals") if types == BINARY_TYPES else ("globals",):
            self.assertAlmostEqual(out[key], ref[key], delta=TOL * max(1.0, abs(ref[key])), msg=key)

    def test_default_and_independent_reproduce_golden(self):
        """Synthetic variables (X, P) are frozen for every loss_dim. The golden losses were frozen when the top-level ordered
        comparisons and boolean operators were products: they now follow loss_dim (checked against the oracle, see C), so for
        loss_dim 0 / 1 only the losses of != / == and of the globals are compared."""
        for name in self.golden:
            for loss_dim in LOSS_DIMS:
                types = BINARY_TYPES if loss_dim == 2 else ("!=", "==")
                for nested in (None, False):
                    with self.subTest(case=name, loss_dim=loss_dim, use_nested_loss_dim=nested):
                        self.assert_matches_golden(name, loss_dim, nested, types=types)

    def test_probabilistic_nested_equalities_are_products(self):
        """With use_nested_loss_dim=False, == / != nested in an expression are weighted model counting (product) for every loss_dim:
        only the top-level constraints follow loss_dim."""
        x, b = intvar(1, 3, shape=3, name="n"), boolvar(name="nb")
        instance = initialized_instances(Model([(x[0] == x[1]) | b, (x[0] != x[1]) + (x[1] != x[2]) <= 1]))[0]
        rows = {x[0]: [.6, .3, .1], x[1]: [.5, .4, .1], x[2]: [.2, .2, .6], b: [.7, .3, 0]}
        preds = torch.tensor([rows[v] for v in instance.var_list], dtype=torch.float64).unsqueeze(0).to(torch.get_default_device())
        d0, d1, d2 = (torch.tensor(rows[v], dtype=torch.float64) for v in x)
        expected = {"(n[0]) == (n[1])": (d0 * d1).sum().item(), "(n[0]) != (n[1])": 1 - (d0 * d1).sum().item(),
                    "(n[1]) != (n[2])": 1 - (d1 * d2).sum().item()}
        for loss_dim in LOSS_DIMS:
            _, P = build_augmented_predictions(preds, instance, loss_dim, False)
            for var, expr in (pair for level in instance.aux_vars_dag for pair in level):
                if str(expr) in expected:
                    with self.subTest(loss_dim=loss_dim, expr=str(expr)):
                        self.assertAlmostEqual(P[0, instance.bool_col[var]].item(), expected[str(expr)], places=12)

    def test_default_option_is_probabilistic(self):
        """The boolean "use_nested_loss_dim" hyperparameter defaults to False, and a non-boolean is an error (never a silent fallback)."""
        self.assertIs(get_hyperparameters(4, {})["use_nested_loss_dim"], False)
        self.assertIs(get_hyperparameters(4, {"use_nested_loss_dim": True})["use_nested_loss_dim"], True)
        with self.assertRaises(TypeError):
            get_hyperparameters(4, {"use_nested_loss_dim": "wmc"})
        instances, _ = prepared("builder_ops")
        preds = prepared("builder_ops")[1][0]
        for bad in ("wmc", "loss_dim", None, 1):
            with self.subTest(use_nested_loss_dim=bad), self.assertRaises(TypeError):
                build_augmented_predictions(preds, instances[0], 1, bad)
            with self.subTest(use_nested_loss_dim=bad), self.assertRaises(TypeError):
                build_augmented_predictions_batched(preds.unsqueeze(0), instances, 1, bad)

    def test_variant_equals_independent_for_product(self):
        for name in self.golden:
            with self.subTest(case=name):
                self.assert_matches_golden(name, 2, True)

    def test_top_level_follows_loss_dim_whatever_nesting(self):
        """Top-level constraints always follow loss_dim: without synthetic variables (base operands and constants only),
        use_nested_loss_dim=False and True give the same losses, for every type and loss_dim."""
        for t in SINGLE_TYPES:
            name = f"single_{t}"
            instances, _ = prepared(name)
            for loss_dim in LOSS_DIMS:
                with self.subTest(case=name, loss_dim=loss_dim):
                    independent, variant = (loss_breakdown(aug(name, loss_dim, nested), instances, loss_dim)
                                            for nested in NESTED_LOSS_DIMS)
                    self.assertGreater(variant["parallel"][t], 0.0)
                    self.assertAlmostEqual(independent["parallel"][t], variant["parallel"][t], places=12)
                    self.assertAlmostEqual(independent["sequential"], variant["sequential"], places=12)

    def test_variant_keeps_notequal_and_equal_on_base_and_constant_operands(self):
        """!= / == keep their formula; gcol (5 - x == 3: coupling with a constant is unique) is identical for every loss_dim."""
        for name, types in (("single_!=", ("!=",)), ("single_==", ("==",)), ("gcol", BINARY_TYPES)):
            for loss_dim in LOSS_DIMS:
                with self.subTest(case=name, loss_dim=loss_dim):
                    self.assert_matches_golden(name, loss_dim, True, types=types)

    def test_independent_never_couples_other_than_product(self):
        """With use_nested_loss_dim=False, the operands of every synthetic variable are independent, whatever the loss_dim."""
        lds = []
        real = criterion._coupling_joint
        def spy(a, b, ld):
            lds.append(ld)
            return real(a, b, ld)
        with patch.object(criterion, "_coupling_joint", spy):
            for name in ("builder_ops", "mixed", "bool_negation"):
                instances, _ = prepared(name)
                for loss_dim in LOSS_DIMS:
                    loss_breakdown(aug(name, loss_dim, False), instances, loss_dim)
        self.assertTrue(lds)
        self.assertEqual(set(lds), {2})


class TestCouplingSensitivity(unittest.TestCase):
    """B. Perturbing one loss_dim of a formula must break exactly the cells using that loss_dim of that formula."""

    # (patched function, perturbation, cases, which loss_dim of a cell (loss_dim, nested) the cases use for that function).
    # The joint is scaled rather than shifted: the builder asserts that no mass falls outside of the augmented domain.
    PERTURBATIONS = (
        # top-level constraints on base operands: loss_dim, whatever use_nested_loss_dim
        ("_tnorm", lambda out: out + 1e-3, ("single_!=", "single_==", "single_or", "single_->"), lambda loss_dim, nested: loss_dim),
        ("_joint_mass", lambda out: out + 1e-3, ("single_<", "single_>="), lambda loss_dim, nested: loss_dim),
        # synthetic variables (only the builder couples full joints): joint_ld, i.e. 2 if not use_nested_loss_dim
        ("_coupling_joint", lambda out: out * 1.01, ("builder_ops",), joint_ld),
    )

    def test_each_loss_dim_of_each_formula_is_observed(self):
        for fn_name, perturb, cases, used_ld in self.PERTURBATIONS:
            real = getattr(criterion, fn_name)
            for k in LOSS_DIMS:
                def perturbed(*args, k=k, real=real, perturb=perturb):
                    out = real(*args)
                    return perturb(out) if args[2] == k else out
                with patch.object(criterion, fn_name, perturbed):
                    for name in cases:
                        for loss_dim in LOSS_DIMS:
                            for nested in NESTED_LOSS_DIMS:
                                with self.subTest(fn=fn_name, k=k, case=name, loss_dim=loss_dim, use_nested_loss_dim=nested):
                                    detected = cell_error(name, loss_dim, nested) > TOL
                                    self.assertEqual(detected, used_ld(loss_dim, nested) == k)


class TestCouplingAgainstOracle(unittest.TestCase):
    """C. Values, validity, exactness, invariants and gradients."""

    def test_parallel_and_sequential_equal_oracle(self):
        for name in oracle_cases():
            for loss_dim in LOSS_DIMS:
                for nested in NESTED_LOSS_DIMS:
                    with self.subTest(case=name, loss_dim=loss_dim, use_nested_loss_dim=nested):
                        self.assertGreater(oracle_value(name, loss_dim, nested), 0.0)
                        self.assertLess(cell_error(name, loss_dim, nested), TOL)

    def test_hand_computed_values(self):
        """Running example of the paper, count([x1, x2, x3], 0) <= 2: P(all three are 0) is min / relu(sum - 2) / product."""
        x = intvar(0, 2, shape=3, name="x")
        instance = initialized_instances(Model((x[0] == 0) + (x[1] == 0) + (x[2] == 0) <= 2))[0]
        p0 = torch.tensor([0.7, 0.8, 0.9], dtype=torch.float64)
        preds = torch.stack([p0, (1 - p0) / 2, (1 - p0) / 2], dim=-1).unsqueeze(0).to(torch.get_default_device())
        for loss_dim, expected in ((0, 0.7), (1, 0.4), (2, 0.7 * 0.8 * 0.9)):
            with self.subTest(loss_dim=loss_dim):
                aug_preds = [build_augmented_predictions(preds, instance, loss_dim, True)]
                self.assertAlmostEqual(calculate_parallel_loss(aug_preds, [instance], loss_dim).item(), expected, places=12)
            # use_nested_loss_dim=False: the sum is built with independent terms, P(sum = 3) = product; its top-level
            # comparison with the constant 2 has a unique coupling, so the loss is the product for every loss_dim
            with self.subTest(loss_dim=loss_dim, use_nested_loss_dim=False):
                aug_preds = [build_augmented_predictions(preds, instance, loss_dim, False)]
                self.assertAlmostEqual(calculate_parallel_loss(aug_preds, [instance], loss_dim).item(), 0.7 * 0.8 * 0.9, places=12)
        # Table 2 of the paper: violation of a | b and a -> b for p = P(a), q = P(b). Top-level constraints on base literals:
        # the same values whatever use_nested_loss_dim (the default, False, is used to build them)
        b = boolvar(shape=2, name="b")
        p, q = 0.7, 0.4
        expected = {"or": (1 - max(p, q), max(1 - p - q, 0.0), (1 - p) * (1 - q)),
                    "->": (min(p, 1 - q), max(p - q, 0.0), p * (1 - q))}
        for op, cons in (("or", b[0] | b[1]), ("->", b[0].implies(b[1]))):
            instance = initialized_instances(Model(cons))[0]
            preds = torch.tensor([[[1 - p, p], [1 - q, q]]], dtype=torch.float64)
            aug_preds = [build_augmented_predictions(preds, instance)]
            for loss_dim in LOSS_DIMS:
                with self.subTest(op=op, loss_dim=loss_dim):
                    loss = calculate_parallel_loss(aug_preds, [instance], loss_dim).item()
                    self.assertAlmostEqual(loss, expected[op][loss_dim], places=12)

    def test_coupling_joint_is_the_quantile_pairing_coupling(self):
        a, b = random_dists(20, 6, seed=1), random_dists(20, 6, seed=2)
        for ld in LOSS_DIMS:
            with self.subTest(ld=ld):
                J = _coupling_joint(a, b, ld)
                self.assertTrue((J >= -1e-12).all())
                torch.testing.assert_close(J.sum(-1), a, rtol=0, atol=1e-12)
                torch.testing.assert_close(J.sum(-2), b, rtol=0, atol=1e-12)
                for r in range(a.shape[0]):
                    expected = torch.zeros(6, 6, dtype=torch.float64, device="cpu")
                    for (i, j), m in oracle_joint(a[r].tolist(), b[r].tolist(), ld).items():
                        expected[i, j] += m
                    torch.testing.assert_close(J[r].cpu(), expected, rtol=0, atol=1e-12)

    def test_synthetic_variables_are_distributions(self):
        for name in ("builder_ops", "mixed", "bool_negation"):
            for loss_dim in LOSS_DIMS:
                with self.subTest(case=name, loss_dim=loss_dim):
                    for X, P in aug(name, loss_dim, True):
                        self.assertTrue((X >= -1e-12).all())
                        torch.testing.assert_close(X.sum(-1), torch.ones_like(X[..., 0]), rtol=0, atol=1e-12)
                        self.assertTrue(((P >= -1e-12) & (P <= 1 + 1e-12)).all())

    def test_one_hot_assignments_count_violated_constraints(self):
        """Every assignment of the variables, as one copy each: the loss is the number of violated constraints."""
        for model in (builder_ops_model(), bool_negation_model(), mixed_constraints_model(4, with_alldifferent=False)):
            instance = initialized_instances(model)[0]
            lb = instance.merged_domain_min
            assignments = list(itertools.product(*[range(v.lb, v.ub + 1) for v in instance.var_list]))
            expected = 0
            for values in assignments:
                for var, v in zip(instance.var_list, values):
                    var._value = v
                expected += sum(0 if c.value() else 1 for c in instance.constraints)
            preds = F.one_hot(torch.tensor(assignments) - lb, instance.merged_domain_size).to(torch.float64)
            for loss_dim in LOSS_DIMS:
                for nested in NESTED_LOSS_DIMS:
                    with self.subTest(model=str(model)[:40], loss_dim=loss_dim, use_nested_loss_dim=nested):
                        aug_preds = [build_augmented_predictions(preds, instance, loss_dim, nested)]
                        loss = calculate_parallel_loss(aug_preds, [instance], loss_dim).item()
                        self.assertAlmostEqual(loss, expected, places=8)

    def test_loss_dim_ordering(self):
        """Lukasiewicz <= product <= Goedel for the violation of !=, or, -> (t-norms are ordered), reversed for ==."""
        for name, increasing in (("single_!=", True), ("single_or", True), ("single_->", True), ("single_==", False)):
            with self.subTest(case=name):
                instances, _ = prepared(name)
                l0, l1, l2 = (calculate_parallel_loss(aug(name, ld, True), instances, ld).item() for ld in LOSS_DIMS)
                self.assertLessEqual(*((l1, l2) if increasing else (l2, l1)))
                self.assertLessEqual(*((l2, l0) if increasing else (l0, l2)))

    def test_reified_constraint_has_the_loss_of_the_constraint(self):
        """loss(c) == loss(c == b) with b true: the loss is the false mass of the synthetic boolean variable of c."""
        x = intvar(1, 4, shape=3, name="r")
        b = boolvar(name="rb")
        exprs = [x[0] < x[1], x[0] + x[1] <= x[2], x[0] != x[1] + 1, (x[0] < x[1]) | (x[2] != x[1]), (x[0] >= x[2]).implies(x[1] > x[0])]
        for expr in exprs:
            direct, reified = initialized_instances(Model(expr), Model(expr == b))
            preds = random_dists(COPIES, reified.max_var_count, reified.merged_domain_size, zeros=0, seed=3)
            preds = torch.softmax(torch.log(preds) + reified.get_domain_onehot_masks(), dim=-1)
            preds[:, reified.var_list.index(b)] = F.one_hot(torch.tensor(1 - reified.merged_domain_min), reified.merged_domain_size).to(preds.dtype)
            rows = [reified.var_list.index(v) for v in direct.var_list]
            for loss_dim in LOSS_DIMS:
                for nested in NESTED_LOSS_DIMS:
                    if not nested and loss_dim != 2:
                        continue  # top-level constraints follow loss_dim, but their reified versions are products
                    with self.subTest(expr=str(expr), loss_dim=loss_dim, use_nested_loss_dim=nested):
                        losses = [calculate_parallel_loss([build_augmented_predictions(p, inst, loss_dim, nested)], [inst], loss_dim).item()
                                  for p, inst in ((preds[:, rows], direct), (preds, reified))]
                        self.assertAlmostEqual(*losses, places=10)

    def test_comonotone_self_coupling_is_exact(self):
        """With loss_dim 0, x - x is exactly 0 (a variable is comonotone with itself), unlike the product."""
        a = F.pad(random_dists(4, 3, seed=4), (2, 0))  # values -2..2, support {0, 1, 2}: x - x stays in the domain
        values = torch.arange(5, device=a.device) - 2
        diff = _push_forward(a, a, values[:, None] - values[None, :], -2, 0)
        torch.testing.assert_close(diff, F.one_hot(torch.tensor(2), 5).to(a.dtype).expand(4, 5))
        self.assertGreater(_push_forward(a, a, values[:, None] - values[None, :], -2, 2)[:, 1].sum().item(), 0.0)

    def test_gradients(self):
        a = random_dists(3, 5, zeros=0, seed=5).requires_grad_(True)
        b = random_dists(3, 5, zeros=0, seed=6).requires_grad_(True)
        pairs = torch.tril(torch.ones(5, 5, dtype=torch.float64, device=a.device), diagonal=-1)
        values = torch.arange(5, device=a.device)
        for ld in LOSS_DIMS:
            with self.subTest(ld=ld):
                # a scaled by 0.9: the CDFs of two distributions tie at 1, a kink of min (subgradient), not checked
                self.assertTrue(torch.autograd.gradcheck(lambda u, v: _coupling_joint(0.9 * u, v, ld), (a, b)))
                self.assertTrue(torch.autograd.gradcheck(lambda u, v: _agreement(u, v, ld), (a, b)))
                self.assertTrue(torch.autograd.gradcheck(lambda u, v: _joint_mass(u, v, ld, pairs), (a, b)))
                weights = torch.rand(3, 5, dtype=torch.float64, device=a.device)
                low_a, low_b = (F.pad(d[:, :3] / d[:, :3].sum(-1, keepdim=True), (0, 2)) for d in (a, b))  # sums stay in the domain
                total = (_push_forward(low_a, low_b, values[:, None] + values[None, :], 0, ld) * weights).sum()
                grad_a, grad_b = torch.autograd.grad(total, (a, b))
                self.assertTrue((grad_a.abs().sum(-1) > 0).all() and (grad_b.abs().sum(-1) > 0).all())


def supported_rows(shape, D, support, seed, requires_grad=False):
    """Random distributions (*shape, D) with mass only on the columns `support` (a slice), from logits (returned too)."""
    g = torch.Generator().manual_seed(seed)
    logits = (3 * torch.randn(*shape, support.stop - support.start, generator=g, dtype=torch.float64, device="cpu"))
    logits = logits.to(torch.get_default_device()).requires_grad_(requires_grad)
    rows = torch.zeros(*shape, D, dtype=torch.float64, device=logits.device)
    rows = torch.cat([rows[..., :support.start], torch.softmax(logits, -1), rows[..., support.stop:]], -1)
    return logits, rows


class TestCompactCouplings(unittest.TestCase):
    """The compact operations of the batched builder (no D x D joint) equal the dense joint (_coupling_joint), values and gradients."""
    D, LB = 9, -4  # values -4..4: sums, differences and products of values in -2..2 stay in the domain

    def dense(self, op, l, r, ld):
        values = torch.arange(self.D, device=l.device) + self.LB
        f = {"sum": operator.add, "sub": operator.sub, "mul": operator.mul}[op]
        return _push_forward(l, r, f(values[:, None], values[None, :]), self.LB, ld)

    def compact(self, op, l, r, ld):
        zero = torch.zeros(l.shape[-2], dtype=torch.long, device=l.device)
        if op == "sum":
            return _sum_of_rows([l, r], [self.LB] * 2, zero, self.LB, ld, self.D, l.dtype)
        if ld == 2 and op == "sub":
            return _sum_of_rows([l, r.flip(-1)], [self.LB, -(self.LB + self.D - 1)], zero, self.LB, 2, self.D, l.dtype)
        return _pairing_pushforward(l, r, {"sub": operator.sub, "mul": operator.mul}[op], self.LB, ld)

    def test_binary_operations_equal_dense_joint(self):
        support = slice(2, 7)  # values -2..2
        for ld in LOSS_DIMS:
            for op in (("sum", "sub") if ld == 2 else ("sum", "sub", "mul")):
                with self.subTest(op=op, ld=ld):
                    (la, a), (lr, r) = (supported_rows((3, 7), self.D, support, s, requires_grad=True) for s in (1, 2))
                    weights = torch.rand(3, 7, self.D, dtype=torch.float64, device=a.device)
                    outs = [fn(op, a, r, ld) for fn in (self.dense, self.compact)]
                    torch.testing.assert_close(outs[1], outs[0], rtol=0, atol=1e-12)
                    grads = [torch.autograd.grad((o * weights).sum(), (la, lr), retain_graph=True) for o in outs]
                    for g_compact, g_dense in zip(grads[1], grads[0]):
                        torch.testing.assert_close(g_compact, g_dense, rtol=0, atol=1e-10)

    def test_nary_sum_equals_left_fold_of_dense_joints(self):
        support = slice(3, 6)  # values -1..1: the sum of 4 of them stays in the domain
        for ld in LOSS_DIMS:
            with self.subTest(ld=ld):
                rows = [supported_rows((3, 5), self.D, support, s)[1] for s in range(4)]
                fold = functools.reduce(lambda x, y: self.dense("sum", x, y, ld), rows)
                zero = torch.zeros(5, dtype=torch.long, device=fold.device)
                compact = _sum_of_rows(rows, [self.LB] * 4, zero, self.LB, ld, self.D, fold.dtype)
                torch.testing.assert_close(compact, fold, rtol=0, atol=1e-12)
                fold3 = functools.reduce(lambda x, y: self.dense("sum", x, y, ld), rows[:3])  # values -3..3, + 1 stays in the domain
                shifted = _sum_of_rows(rows[:3], [self.LB] * 3, zero + 1, self.LB, ld, self.D, fold.dtype)  # + constant 1
                torch.testing.assert_close(shifted[..., 1:], fold3[..., :-1], rtol=0, atol=1e-12)

    def test_joint_mass_equals_dense_joint(self):
        for ld in LOSS_DIMS:
            for name in ("<", "<=", ">", ">="):
                with self.subTest(ld=ld, cons=name):
                    a, b = random_dists(4, 5, 6, seed=7), random_dists(1, 5, 6, seed=8)  # zeros, and broadcast of b
                    pairs = criterion.get_inequality_loss_mask(name, 6, a.device).to(a.dtype)
                    dense = (_coupling_joint(*torch.broadcast_tensors(a, b), ld) * pairs).sum((-2, -1))
                    torch.testing.assert_close(_joint_mass(a, b, ld, pairs), dense, rtol=0, atol=1e-12)


class TestBatchedBuilder(unittest.TestCase):
    """build_augmented_predictions_batched (all instances at once, compact operations) equals the per-instance builder."""

    def test_equals_per_instance_builder(self):
        for name in {**golden_cases(), **oracle_cases()}:
            instances, preds = prepared(name)
            for loss_dim in LOSS_DIMS:
                for nested in NESTED_LOSS_DIMS:
                    with self.subTest(case=name, loss_dim=loss_dim, use_nested_loss_dim=nested):
                        packed = build_augmented_predictions_batched(preds, instances, loss_dim, nested)
                        reference = aug(name, loss_dim, nested)
                        for (X, P), (rX, rP) in zip(split_augmented_predictions(packed, instances), reference):
                            torch.testing.assert_close(X, rX, rtol=0, atol=1e-12)
                            torch.testing.assert_close(P, rP, rtol=0, atol=1e-12)
                        self.assertAlmostEqual(calculate_parallel_loss(packed, instances, loss_dim).item(),
                                               calculate_parallel_loss(reference, instances, loss_dim).item(), places=10)

    def test_float32_matches_float64(self):
        """In float32 the CDFs total slightly less than 1: the tail of the quantile pairing must not put mass outside of the support
        (it used to land on the last value of the domain, then outside of it after 3 * x)."""
        from cpmpy.consformer.heterogenous import build_simple_heterogenous_models
        instances = initialized_instances(*build_simple_heterogenous_models(dataset_size=64))  # enough rounding cases
        masks = torch.stack([inst.get_domain_onehot_masks().to(torch.float64) for inst in instances]).unsqueeze(1)
        g = torch.Generator().manual_seed(3)
        logits = torch.randn(len(instances), COPIES, instances[0].max_var_count, instances[0].merged_domain_size,
                             generator=g, dtype=torch.float64, device="cpu").to(torch.get_default_device())
        preds = torch.softmax(logits + masks, -1)
        for loss_dim in LOSS_DIMS:
            for nested in NESTED_LOSS_DIMS:
                with self.subTest(loss_dim=loss_dim, use_nested_loss_dim=nested):
                    X64, P64 = build_augmented_predictions_batched(preds, instances, loss_dim, nested)
                    X32, P32 = build_augmented_predictions_batched(preds.float(), instances, loss_dim, nested)
                    torch.testing.assert_close(X32.double(), X64, rtol=0, atol=1e-5)
                    torch.testing.assert_close(P32.double(), P64, rtol=0, atol=1e-5)

    def test_gradients_equal_per_instance_builder(self):
        """Gradients w.r.t. the logits of the (domain-masked) softmax, like in training: subgradients at kinks along directions that
        the softmax projects out (masked values, total mass) may differ between equivalent formulas, and never reach the model."""
        for name in ("builder_ops", "mixed", "bool_negation", "gcol", "bool_sum"):
            instances, _ = prepared(name)
            masks = [inst.get_domain_onehot_masks().to(torch.float64) for inst in instances]
            logits = [3 * torch.randn(COPIES, inst.max_var_count, inst.merged_domain_size, dtype=torch.float64,
                                      generator=torch.Generator().manual_seed(i), device="cpu").to(torch.get_default_device())
                      for i, inst in enumerate(instances)]
            for loss_dim in LOSS_DIMS:
                for nested in NESTED_LOSS_DIMS:
                    with self.subTest(case=name, loss_dim=loss_dim, use_nested_loss_dim=nested):
                        grads = []
                        for batched in (True, False):
                            leaves = [l.clone().requires_grad_(True) for l in logits]
                            preds = [torch.softmax(l + m, -1) for l, m in zip(leaves, masks)]
                            if batched:
                                packed = build_augmented_predictions_batched(preds, instances, loss_dim, nested)
                                per_instance = split_augmented_predictions(packed, instances)
                            else:
                                packed = per_instance = [build_augmented_predictions(p, i, loss_dim, nested) for p, i in zip(preds, instances)]
                            loss = calculate_parallel_loss(packed, instances, loss_dim) + sum(
                                calculate_sequential_loss(X, i, loss_dim, bool_probs=P) for (X, P), i in zip(per_instance, instances))
                            grads.append(torch.autograd.grad(loss, leaves))
                        for g_batched, g_reference in zip(*grads):
                            torch.testing.assert_close(g_batched, g_reference, rtol=0, atol=1e-10)


if __name__ == "__main__":
    if "--golden" in sys.argv:
        generate_golden()
    else:
        unittest.main()

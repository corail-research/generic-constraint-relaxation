#!/usr/bin/env python
"""
Invariants of the loss, checked on small CSPs without any formula of the implementation (no oracle, no golden values):
    1. Static vs dynamic: one static instance with a repeated dataset gives the same loss (and gradients) as the same instance
       copied into a dynamic batch, parallelized over instances. Checked on the loss pipeline of the trainer, on the
       sequential reference, and on whole epochs of Trainer._run_epoch_iter.
    2. With loss_dim=2 (product t-norm), use_nested_loss_dim=True and False give identical synthetic variables, losses and
       gradients: the t-norm of loss_dim 2 is the product, i.e. the independent coupling used by the probabilistic option.
    3. Every solution found by cpmpy has a loss of 0, for every loss_dim and use_nested_loss_dim, on primitive constraints and
       on the cpmpy decompositions of global constraints (not alldifferent / gcc, which have a dedicated relaxation).
       The cases that fail because of a known limitation of the method are listed in docs/LIMITATIONS.md.
Run with the whole suite (from the root of the repository): python -m unittest discover -s tests -t .
Run alone: python -m unittest tests.test_invariants
"""

import copy
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import cpmpy as cp
from cpmpy import Model, intvar, boolvar
from generic_consformer.model import criterion
from generic_consformer.model.criterion import (build_augmented_predictions, build_augmented_predictions_batched,
                                              split_augmented_predictions, calculate_parallel_loss, calculate_sequential_loss)
from generic_consformer.model.trainer import Trainer
from tests import test_consformer as base_tests  # module import: its TestCases are not collected again here
from tests.test_consformer import initialized_instances, mixed_constraints_model, bool_negation_model, global_cardinality_model
from tests.test_coupling import gcol_model, builder_ops_model

LOSS_DIMS = (0, 1, 2)
NESTED_LOSS_DIMS = (False, True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------------------------------------------- models

def decompositions_model():
    """Global constraints that cpmpy decomposes into primitive constraints (no dedicated loss)."""
    x = intvar(0, 3, shape=6, name="d")
    e = intvar(1, 4, shape=2, name="e")
    b = boolvar(shape=3, name="db")
    return Model([
        cp.Increasing(x[:3]),
        cp.AllDifferentExcept0(x[2:5]),
        cp.Count(x, 0) == 1,
        cp.Among(x, [1, 2]) >= 2,
        cp.AllEqual([x[5], x[1]]),
        cp.IfThenElse(b[0], x[3] < x[4], x[3] > x[4]),
        cp.Xor(b),
        cp.NoOverlap([x[0], x[3]], [1, 1], e),
    ])


def arithmetic_model():
    """Synthetic integer variables of every supported kind (n-ary sum, sub, neg, single-term wsum, count) and nested booleans."""
    x = intvar(1, 4, shape=5, name="a")
    b = boolvar(shape=2, name="ab")
    return Model([
        cp.sum(x[:4]) == 9,
        x[0] + x[1] <= x[2] + 2,
        x[0] - x[1] != x[2] - 2,
        3 * x[3] >= x[4] + 1,
        5 - x[4] == 2,
        (x[0] == 2) + (x[1] == 2) + (x[2] == 2) <= 2,
        (x[1] > x[2]) == b[0],
        b[1].implies((x[0] < x[1]) & (x[2] != x[3])),
        (x[0] != x[4]) | ~b[1],
        -x[2] + x[3] != x[4],
    ])


def binary_types_model():
    """Satisfiable model with every binary constraint type, between variables, constants, synthetic integers and booleans,
    and negated literals (mixed_constraints_model of test_consformer.py is unsatisfiable)."""
    x = intvar(1, 4, shape=5, name="m")
    b = boolvar(shape=3, name="mb")
    return Model([
        x[0] != x[1], x[2] < x[0], x[1] <= x[3], x[4] > x[1], x[3] >= 2, x[0] == x[4],
        5 - x[1] == 3,
        x[1] + x[2] <= 2 * x[3],
        x[0] + x[2] != x[1],
        (x[0] < x[1]) | (x[2] == 1),
        (x[0] == x[1]).implies(x[2] > 2),
        ~(x[0] == 1) & (x[4] != 1),
        b[0] | ~b[1], b[1].implies(~b[2]), (~b[2]) != (x[1] < x[2]), b[0].implies(x[3] > x[2]),
    ])


def element_model():
    """Elements of variables, constants, booleans and expressions, indexed by variables and expressions, also nested and reified."""
    x, b = intvar(0, 3, shape=4, name="v"), boolvar(shape=2, name="vb")
    i, j = intvar(0, 3, name="vi"), intvar(0, 1, name="vj")
    return Model([
        x[i] == 2,
        cp.Element([3, 1, x[0]], j + b[0]) >= x[1],
        b[1].implies(x[i] != x[3]),
        cp.Element([~b[0], b[1]], j) == 1,
        cp.Element([x[0] + 1, x[1]], j) <= 3,
        cp.Element(list(x), cp.Element([2, 0], j)) != 1,
    ])


# Fractional predictions (tests 1 and 2): globals with a dedicated loss included
FRACTIONAL_CASES = {
    "gcol": lambda: gcol_model(6),
    "mixed_alldifferent": lambda: mixed_constraints_model(5),
    "builder_ops": builder_ops_model,
    "bool_negation": bool_negation_model,
    "gcc": global_cardinality_model,
    "decompositions": decompositions_model,
    "arithmetic": arithmetic_model,
    "binary_types": binary_types_model,
    "element": element_model,
}

# Solutions (test 3): primitive constraints and decompositions only
SOLVED_CASES = {
    "gcol": lambda: gcol_model(6),
    "binary_types": binary_types_model,
    "builder_ops": builder_ops_model,
    "bool_negation": bool_negation_model,
    "decompositions": decompositions_model,
    "arithmetic": arithmetic_model,
    "element": element_model,
}


# ---------------------------------------------------------------------------------------------------------------- helpers

def random_logits(instance, rows, seed):
    """Seeded logits, sampled on the cpu (same values on every machine), then moved to the default device (cuda when
    available, set by test_consformer.py) where the losses and gradients are computed."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = 3 * torch.randn(rows, instance.max_var_count, instance.merged_domain_size, generator=g, dtype=torch.float64,
                             device="cpu")
    return logits.to(torch.get_default_device())


def masked_softmax(logits, instance):
    """Predictions restricted to each variable's domain, as produced by the model."""
    return torch.softmax(logits + instance.get_domain_onehot_masks().to(logits.dtype), dim=-1)


def trainer_pipeline_loss(preds, instances, loss_dim, nested):
    """Loss as summed by Trainer._run_single_batch: batched builder, parallel loss over all instances, then the sequential
    constraints of each instance. preds: (len(instances), A, max_var_count, D)."""
    packed = build_augmented_predictions_batched(preds, instances, loss_dim, nested)
    loss = calculate_parallel_loss(packed, instances, loss_dim)
    for (X, P), inst in zip(split_augmented_predictions(packed, instances), instances):
        loss = loss + calculate_sequential_loss(X, inst, loss_dim, bool_probs=P)
    return loss


def reference_pipeline_loss(preds, instances, loss_dim, nested):
    """Per-instance builder, and every constraint computed one at a time by calculate_sequential_loss (nothing parallel)."""
    loss = 0.0
    with patch.object(criterion, "PARALLELIZABLE_CONSTRAINTS_ADJ", set()):
        for p, inst in zip(preds, instances):
            X, P = build_augmented_predictions(p, inst, loss_dim, nested)
            loss = loss + calculate_sequential_loss(X, inst, loss_dim, bool_probs=P)
    return loss


PIPELINES = {"trainer": trainer_pipeline_loss, "reference": reference_pipeline_loss}


def cpmpy_solutions(model, instance, limit=20):
    """Up to `limit` solutions of the model found by cpmpy, as values of instance.var_list (one row per solution)."""
    sols = []
    model.solveAll(solution_limit=limit, display=lambda: sols.append([int(v.value()) for v in instance.var_list]))
    return sols


def one_hot_solutions(sols, instance):
    values = torch.tensor(sols, dtype=torch.long) - instance.merged_domain_min
    return F.one_hot(values, instance.merged_domain_size).to(torch.float64).to(torch.get_default_device())


def assert_close_loss(test, a, b, msg=None):
    test.assertAlmostEqual(float(a), float(b), delta=1e-9 * max(1.0, abs(float(a))), msg=msg)


class FixedOutputs(nn.Module):
    """Stand-in for the ConsFormer: returns the given predictions, one tensor per call (batch), whatever the inputs.
    The scale parameter (1, never updated with lr=0) only gives the loss a gradient path for backward()."""

    def __init__(self, outputs):
        super().__init__()
        self.scale = nn.Parameter(torch.ones((), dtype=torch.float64))
        self.outputs = outputs
        self.calls = 0

    def forward(self, inputs, *args, **kwargs):
        out = self.outputs[self.calls] * self.scale
        self.calls += 1
        return out, out


# ------------------------------------------------------------------------------------------------------------------ tests

class TestStaticEqualsDynamic(unittest.TestCase):
    """1. One static instance with a repeated dataset == the same instance copied into a dynamic batch."""
    ROWS, COPIES = 5, 2  # dataset rows (= dynamic instances), assignment augmentation

    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for name, make in FRACTIONAL_CASES.items():
            model = make()
            cls.cases[name] = {"static": initialized_instances(model),
                               "deepcopy": initialized_instances(*[copy.deepcopy(model) for _ in range(cls.ROWS)]),
                               "same_model": initialized_instances(*[model] * cls.ROWS)}

    def assert_same_instance(self, static, dynamic):
        """The copies are the same instance: same variables (rows of the predictions), domains, and constraints."""
        ref = static[0]
        for inst in dynamic:
            self.assertEqual([str(v) for v in inst.var_list], [str(v) for v in ref.var_list])
            self.assertEqual([str(c) for c in inst.constraints], [str(c) for c in ref.constraints])
            self.assertEqual((inst.merged_domain_min, inst.merged_domain_size, inst.aug_merged_domain_min, inst.aug_merged_domain_size),
                             (ref.merged_domain_min, ref.merged_domain_size, ref.aug_merged_domain_min, ref.aug_merged_domain_size))

    def test_loss_and_gradients_static_equal_dynamic(self):
        R, A = self.ROWS, self.COPIES
        for case_i, (name, insts) in enumerate(self.cases.items()):
            static = insts["static"]
            n, D = static[0].max_var_count, static[0].merged_domain_size
            logits = random_logits(static[0], R * A, seed=100 + case_i)
            for how in ("deepcopy", "same_model"):
                dynamic = insts[how]
                self.assert_same_instance(static, dynamic)
                for pipeline, loss_fn in PIPELINES.items():
                    for loss_dim in LOSS_DIMS:
                        for nested in NESTED_LOSS_DIMS:
                            with self.subTest(case=name, copies=how, pipeline=pipeline, loss_dim=loss_dim, use_nested_loss_dim=nested):
                                leaf_s, leaf_d = (logits.clone().requires_grad_(True) for _ in range(2))
                                # static: (1, R * A) copies of the one instance; dynamic: R instances of A copies (same flat order)
                                loss_s = loss_fn(masked_softmax(leaf_s, static[0]).view(1, R * A, n, D), static, loss_dim, nested)
                                loss_d = loss_fn(masked_softmax(leaf_d, dynamic[0]).view(R, A, n, D), dynamic, loss_dim, nested)
                                self.assertGreater(float(loss_s), 0.0)
                                assert_close_loss(self, loss_s, loss_d)
                                grad_s, = torch.autograd.grad(loss_s, leaf_s)
                                grad_d, = torch.autograd.grad(loss_d, leaf_d)
                                torch.testing.assert_close(grad_d, grad_s, rtol=1e-9, atol=1e-10)

    def run_epoch(self, instances, batch, outputs, loss_dim, nested, batch_size):
        model = FixedOutputs(outputs)
        trainer = Trainer(
            model=model, device=DEVICE,
            train_loader=DataLoader(TensorDataset(*batch), batch_size=batch_size),
            has_labels=False, test_loader=None,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.0), num_epochs=1, acc_in_train=False,
            hyperparams={"assignment_augment_factor": self.COPIES, "batch_size": batch_size, "domain_encoding": "no",
                         "quad_regularizer_coef": 0, "lin_regularizer_coef": 0,
                         "loss_dim": loss_dim, "use_nested_loss_dim": nested},
            train_cpm_instances=instances,
        )
        loss, _ = trainer._run_epoch_iter(trainer.train_loader, instances, "training")
        return loss, model.calls

    def test_trainer_epoch_static_equals_dynamic(self):
        """Whole epochs of the trainer (batch slicing of the dynamic instances, an incomplete last batch, static / dynamic
        reshapes, averaging), with a stand-in model returning the same predictions in both cases."""
        R, A, batch_size = self.ROWS, self.COPIES, 2
        for case_i, (name, insts) in enumerate(self.cases.items()):
            static, dynamic = insts["static"], insts["deepcopy"]
            flat = masked_softmax(random_logits(static[0], R * A, seed=200 + case_i), static[0])
            # dataset row r, copy a is flat[r * A + a] in both layouts: one output tensor per batch of batch_size rows
            outputs = [flat[start * A:(start + batch_size) * A] for start in range(0, R, batch_size)]
            static_batch = base_tests.TestParallelMatchesSequential.trainer_batch(static, batch_size=R)
            dynamic_batch = base_tests.TestParallelMatchesSequential.trainer_batch(dynamic)
            for loss_dim in LOSS_DIMS:
                for nested in NESTED_LOSS_DIMS:
                    with self.subTest(case=name, loss_dim=loss_dim, use_nested_loss_dim=nested):
                        loss_s, calls_s = self.run_epoch(static, static_batch, outputs, loss_dim, nested, batch_size)
                        loss_d, calls_d = self.run_epoch(dynamic, dynamic_batch, outputs, loss_dim, nested, batch_size)
                        self.assertEqual(calls_s, len(outputs))
                        self.assertEqual(calls_d, len(outputs))
                        self.assertGreater(loss_s, 0.0)
                        # the trainer accumulates the batch loss in float32
                        self.assertAlmostEqual(loss_s, loss_d, delta=1e-6 * max(1.0, abs(loss_s)))


class TestProductLossDimIgnoresNesting(unittest.TestCase):
    """2. loss_dim=2: use_nested_loss_dim=True and False are identical (product t-norm = independent coupling)."""
    COPIES = 3

    @classmethod
    def setUpClass(cls):
        cls.cases = {name: initialized_instances(make(), make()) for name, make in FRACTIONAL_CASES.items()}
        cls.cases["all_cases_in_one_batch"] = initialized_instances(*[make() for make in FRACTIONAL_CASES.values()])

    def test_synthetic_variables_identical(self):
        for case_i, (name, instances) in enumerate(self.cases.items()):
            preds = [masked_softmax(random_logits(inst, self.COPIES, seed=300 + 10 * case_i + k), inst) for k, inst in enumerate(instances)]
            with self.subTest(case=name, builder="batched"):
                X0, P0 = build_augmented_predictions_batched(preds, instances, 2, False)
                X1, P1 = build_augmented_predictions_batched(preds, instances, 2, True)
                torch.testing.assert_close(X1, X0, rtol=0, atol=1e-12)
                torch.testing.assert_close(P1, P0, rtol=0, atol=1e-12)
            for k, (p, inst) in enumerate(zip(preds, instances)):
                with self.subTest(case=name, builder="per_instance", instance=k):
                    X0, P0 = build_augmented_predictions(p, inst, 2, False)
                    X1, P1 = build_augmented_predictions(p, inst, 2, True)
                    torch.testing.assert_close(X1, X0, rtol=0, atol=1e-12)
                    torch.testing.assert_close(P1, P0, rtol=0, atol=1e-12)

    def test_losses_and_gradients_identical(self):
        for case_i, (name, instances) in enumerate(self.cases.items()):
            logits = [random_logits(inst, self.COPIES, seed=400 + 10 * case_i + k) for k, inst in enumerate(instances)]
            for pipeline, loss_fn in PIPELINES.items():
                with self.subTest(case=name, pipeline=pipeline):
                    losses, grads = [], []
                    for nested in NESTED_LOSS_DIMS:
                        leaves = [l.clone().requires_grad_(True) for l in logits]
                        preds = torch.stack([masked_softmax(l, inst) for l, inst in zip(leaves, instances)])
                        loss = loss_fn(preds, instances, 2, nested)
                        losses.append(loss)
                        grads.append(torch.autograd.grad(loss, leaves))
                    self.assertGreater(float(losses[0]), 0.0)
                    assert_close_loss(self, losses[1], losses[0])
                    for g1, g0 in zip(grads[1], grads[0]):
                        torch.testing.assert_close(g1, g0, rtol=1e-9, atol=1e-10)


class ZeroLossChecks:
    """Checks of test 3, as a mixin of unittest.TestCase (not a TestCase itself, so its tests are not collected twice).
    The cases that fail because of a known limitation of the method are listed in docs/LIMITATIONS.md."""
    MAX_SOLUTIONS = 20

    def assert_zero_loss(self, preds, instances, label):
        for pipeline, loss_fn in PIPELINES.items():
            for loss_dim in LOSS_DIMS:
                for nested in NESTED_LOSS_DIMS:
                    with self.subTest(case=label, pipeline=pipeline, loss_dim=loss_dim, use_nested_loss_dim=nested):
                        self.assertAlmostEqual(float(loss_fn(preds, instances, loss_dim, nested)), 0.0, delta=1e-9)

    def solved(self, make):
        model = make()
        instance = initialized_instances(model)[0]
        sols = cpmpy_solutions(model, instance, self.MAX_SOLUTIONS)
        self.assertTrue(sols, f"{model}: the model must be satisfiable for the test to mean anything")
        for row in sols:  # the solutions satisfy every constraint the loss is computed on
            for var, v in zip(instance.var_list, row):
                var._value = v
            self.assertTrue(all(c.value() for c in instance.constraints))
        return model, instance, sols


class TestSolutionsHaveZeroLoss(ZeroLossChecks, unittest.TestCase):
    """3. Solutions found by cpmpy have zero loss, for every loss_dim and use_nested_loss_dim (no alldifferent / gcc).
    Cases failing because of a known limitation of the method are listed in docs/LIMITATIONS.md."""

    def test_each_case_static(self):
        """Each case alone, its solutions as the copies of one static instance."""
        for name, make in SOLVED_CASES.items():
            _, instance, sols = self.solved(make)
            self.assert_zero_loss(one_hot_solutions(sols, instance).unsqueeze(0), [instance], name)

    def test_all_cases_in_one_dynamic_batch(self):
        """All cases together, as a dynamic batch of instances of different sizes (shared merged domains)."""
        models, solutions = [], []
        for make in SOLVED_CASES.values():
            model, instance, sols = self.solved(make)
            models.append(model)
            solutions.append(sols)
        instances = initialized_instances(*models)  # merged domains over all cases
        A = min(len(s) for s in solutions)
        for inst, sols in zip(instances, solutions):
            self.assertEqual(len(inst.var_list), len(sols[0]))
        preds = torch.stack([F.pad(one_hot_solutions(sols[:A], inst), (0, 0, 0, inst.max_var_count - inst.var_count))
                             for inst, sols in zip(instances, solutions)])
        self.assert_zero_loss(preds, instances, "all_cases")


if __name__ == "__main__":
    unittest.main()

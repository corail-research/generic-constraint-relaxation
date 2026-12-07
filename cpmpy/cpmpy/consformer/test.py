#!/usr/bin/env python
"""Regression tests for the generic Consformer training pipeline.

The tests deliberately use tiny, self-contained CP models rather than
pre-generated Sudoku files.  This keeps them fast and makes every expected
value inspectable.  They cover the path from a CPMpy constraint model through
constraint compilation, differentiable losses, the Transformer, and one
optimizer update.

The loss assertions mirror the implementation's quadratic penalty: for an
``AllDifferent`` constraint over a domain of the same size, the loss is the
mean of ``(sum_i p_i(value) - 1)^2``.  This is the quadratic transformation of
the continuous violation penalty described in Section 3.3 of the Consformer
paper.

This file is the entry point of the whole test suite: running it also runs every
``test*.py`` module of the ``tests/`` folder, and of ``tests/limitations/`` (tests
of the known limitations of the method, which fail until they are fixed, see
LIMITATIONS.md). See ``load_tests`` at the bottom.
Run, from any folder:
    python cpmpy/consformer/test.py                       (path relative to the cpmpy repo)
    python cpmpy/consformer/test.py --skip-limitations    (without tests/limitations)
    python -m unittest cpmpy.consformer.test              (from the cpmpy repo folder)
Run a single test module of the folder (from the cpmpy repo folder):
    python -m unittest cpmpy.consformer.tests.test_invariants
"""

import importlib
import itertools
import math
import numbers
import operator
import pkgutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if not __package__:  # run as a script (python test.py): make the cpmpy package importable from any working directory
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from cpmpy import AllDifferent, AllEqual, GlobalCardinalityCount, Model, intvar, boolvar
from cpmpy.exceptions import NotSupportedError
from cpmpy.expressions.core import Expression
from cpmpy.consformer.instance import CPM_instance
from cpmpy.transformations.get_variables import get_variables
from cpmpy.expressions.variables import NegBoolView
from cpmpy.consformer.model import criterion
from cpmpy.consformer.model.criterion import (
    build_augmented_predictions,
    _alldifferent_loss,
    _bool_violation,
    _primitive_violation,
    _cardinality_loss,
    get_inequality_loss_mask,
    calculate_accuracy,
    calculate_parallel_loss,
    calculate_sequential_loss,
    build_augmented_predictions_batched,
    solved_instances,
    loss_check_misses_solutions,
    get_label_accuracy,
    PARALLELIZABLE_CONSTRAINTS_ADJ,
)
from cpmpy.consformer.model.solvers import ConsFormer, random_assignment
from cpmpy.consformer.model.consformer import get_hyperparameters
from cpmpy.consformer.model.trainer import Trainer
from cpmpy.solvers.consformer import CPM_consformer

if torch.cuda.is_available():
    torch.set_default_device('cuda')

def one_hot(values, lower_bound=1, domain_size=3):
    """Encode integer assignments with the convention used by CPM_consformer."""
    return F.one_hot(values - lower_bound, num_classes=domain_size).to(torch.float32)


def all_different_model_with_constant(lower_bound=1):
    """Return a three-variable model with one fixed and one global constraint."""
    variables = intvar(lower_bound, lower_bound + 2, shape=3, name="value")
    return Model(AllDifferent(variables), variables[0] == lower_bound + 1)


def all_different_model(lower_bound=1):
    """Return a three-variable model with alldifferent constraint."""
    variables = intvar(lower_bound, lower_bound + 2, shape=3, name="value")
    return Model(AllDifferent(variables))


def graph_coloring_model():
    """Return a three-node path represented only by binary ``!=`` constraints."""
    colors = intvar(1, 3, shape=3, name="color")
    return Model(colors[0] != colors[1], colors[1] != colors[2])


def global_cardinality_model(lower_bound=1, counts=(1, 1, 1)):
    """Return a three-variable model with one GlobalCardinalityCount constraint."""
    variables = intvar(lower_bound, lower_bound + 2, shape=3, name="value")
    values = list(range(lower_bound, lower_bound + 3))
    return Model(GlobalCardinalityCount(variables, values, list(counts)))

def inequalities_model():
    """Return a three-variable model with inequality constraints."""
    vars = intvar(1, 3, shape=3, name="vars")
    return Model(vars[0] <= vars[1], vars[1] > vars[2])


def heterogeneous_domain_model(fix_first_variable=False):
    """Return a satisfiable model whose three variables have distinct intervals.

    The intervals deliberately overlap without being equal.  Their shared
    representation must retain the mathematical values 1 through 5 rather
    than treating all three variables as though they had domain ``[1, 5]``.
    """
    first = intvar(1, 2, name="hetero_first")
    second = intvar(2, 4, name="hetero_second")
    third = intvar(3, 5, name="hetero_third")
    constraints = [AllDifferent([first, second, third])]
    if fix_first_variable:
        constraints.append(first == 1)
    return Model(constraints)


def initialized_instances(*models, merged_domain=None, aug_domain=None):
    """Build the solver representation used by both the loss and the trainer, the same way as CPM_consformer.train:
    decomposition, then base and augmented initialization with domains/sizes merged over all the given models.
    merged_domain / aug_domain: optional (min, size) overrides."""
    instances = [CPM_instance(model.constraints) for model in models]
    for instance in instances:
        instance.decompose_model(instance.base_cpm_expr)
    dmin = min(i.domain_lb for i in instances)
    dmax = max(i.domain_ub for i in instances)
    amin = min(i.aug_domain_lb for i in instances)
    amax = max(i.aug_domain_ub for i in instances)
    merged_domain = merged_domain or (dmin, dmax - dmin + 1)
    aug_domain = aug_domain or (amin, amax - amin + 1)
    max_var_count = max(i.var_count for i in instances)
    aug_max_var_count = max(i.aug_var_count for i in instances)
    for instance in instances:
        instance.initialize_base_model(merged_domain[0], merged_domain[1], max_var_count)
        instance.initialize_augmented_model(aug_domain[0], aug_domain[1], aug_max_var_count)
    return instances


def initialized_instance(model, **kwargs):
    return initialized_instances(model, **kwargs)[0]


def edge_pairs(instance, cons_type, key=(0, 0)):
    """Set of (lhs, rhs) edges of a constraint type, between two operands of the given kinds (see CPM_instance.edges)."""
    edges = instance.edges.get(cons_type, {}).get(key)
    if edges is None:
        return set()
    return set(zip(edges["lhs"].tolist(), edges["rhs"].tolist()))


def pair_violation(op, x, loss_dim, adjacency=None):
    """
    Violation (summed) of x[:, 0] op x[:, 1] for x (B, 2, D), or, with an adjacency (B, N, N), of x[b, s] op x[b, t] for
    every edge adjacency[b, s, t] = 1 of x (B, N, D): the formula of a top-level binary constraint (_primitive_violation).
    """
    if adjacency is None:
        lhs, rhs = x[:, 0], x[:, 1]
    else:
        b, s, t = adjacency.nonzero(as_tuple=True)
        lhs, rhs = x[b, s], x[b, t]
    return _primitive_violation(op, lhs, rhs, loss_dim).sum()


def augmented(predictions, instance):
    """(X, P) of a (A, max_var_count, merged_domain_size) prediction tensor, see build_augmented_predictions."""
    return build_augmented_predictions(predictions, instance)


def sequential_reference_loss(aug_preds, instances, loss_dim, log_loss=False):
    """
    Sequential reference of the loss: every constraint of every instance, for every copy, computed one at a time
    (PARALLELIZABLE_CONSTRAINTS_ADJ emptied, so calculate_sequential_loss also computes the binary constraints).
    """
    loss = torch.tensor(0.0)
    with patch.object(criterion, "PARALLELIZABLE_CONSTRAINTS_ADJ", set()):
        for (X, P), instance in zip(aug_preds, instances):
            for a in range(X.shape[0]):
                loss = loss + calculate_sequential_loss(X[a:a + 1], instance, loss_dim, bool_probs=P[a:a + 1], log_loss=log_loss)
    return loss


def full_loss(aug_preds, instances, loss_dim):
    """Loss as computed by the trainer: parallel loss over all instances, plus the remaining sequential constraints."""
    loss = calculate_parallel_loss(aug_preds, instances, loss_dim)
    for (X, P), instance in zip(aug_preds, instances):
        loss = loss + calculate_sequential_loss(X, instance, loss_dim, bool_probs=P)
    return loss


def small_consformer(domain_size=3, model_class=ConsFormer):
    """A deterministic, CPU-friendly ConsFormer configuration for contract tests."""
    return model_class(
        input_size=domain_size,
        embedding_size=6,
        hidden_size=6,
        num_heads=1,
        expand_size=12,
        output_size=domain_size,
        drop_out=0.0,
        num_layers=1,
        vocab_size=domain_size,
        subset_threshold=0.0,
        ape_dim=1,
        mixing_strategy="add",
        rpe="mask",
        tau=1.0,
        no_gumbel=True,
    )


class RecordingConsFormer(ConsFormer):
    """ConsFormer spy that retains tensors at the train-loop boundaries."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.forward_inputs = []
        self.forward_outputs = []

    def forward(self, *args, **kwargs):
        self.forward_inputs.append(args[0].detach().clone())
        predictions, logits = super().forward(*args, **kwargs)
        self.forward_outputs.append(predictions.detach().clone())
        return predictions, logits


class TestTrainerDataLoaderAssembly(unittest.TestCase):
    """Specification for the tensors assembled before ``Trainer`` is created.

    * A fixed CPMpy expression must replace the corresponding input value,
      including when caller-provided data contains a conflicting value.
    * Every other synthetic integer value starts at the model domain's lower
      bound.  After one-hot conversion, editable variables are deliberately
      blank (all zero) so the trainer can initialize them.
    * For a static model, synthetic data creates exactly
      ``synthetic_dataset_size`` examples; supplied data instead determines
      the dataset size.
    * Inputs, graphs, editability masks, and padding masks share the same
      batch and variable dimensions.  The input embedding dimension is the
      CPMpy domain size and every graph has square variable dimensions.
    """

    @staticmethod
    def _assemble_loaders(model, *, data=None, variable_mask=None, hyperparams=None):
        """Run dataset assembly while retaining the raw values sent to the encoder."""
        raw_encoder_args = []
        original_list_to_onehot = CPM_consformer.list_to_onehot

        def record_encoder_input(solver, values, variables_mask=None, padding_mask=None):
            raw_encoder_args.append(
                (
                    values.detach().clone(),
                    None if variables_mask is None else variables_mask.detach().clone(),
                    None if padding_mask is None else padding_mask.detach().clone(),
                )
            )
            return original_list_to_onehot(solver, values, variables_mask)

        with tempfile.TemporaryDirectory() as output_dir, patch(
            "cpmpy.solvers.consformer.build_trainer"
        ) as build_trainer, patch.object(
            CPM_consformer, "list_to_onehot", new=record_encoder_input
        ):
            build_trainer.return_value.train.return_value = {}
            solver = CPM_consformer()
            solver.train(
                [model],
                data=data,
                variable_mask=variable_mask,
                hyperparams=hyperparams or {},
                model_save_path=output_dir,
            )

            train_loader = build_trainer.call_args.args[1]
            test_loader = build_trainer.call_args.args[2]

        return solver, train_loader, test_loader, raw_encoder_args

    def test_synthetic_static_dataset_preserves_cp_values_and_domain_defaults(self):
        """Synthetic static data repeats the CPMpy value and default-fills every other slot."""
        synthetic_size = 4
        solver, train_loader, test_loader, raw_encoder_args = self._assemble_loaders(
            all_different_model_with_constant(lower_bound=3),
            hyperparams={
                "batch_size": 2,
                "synthetic_dataset_size": synthetic_size,
                "train_proportion": 1.0,
                "val_proportion": 0.0,
                "quad_regularizer_coef": 0,
                "lin_regularizer_coef": 0,
                "loss_dim": 1,
            },
        )
        inputs, graphs, editable, padding, dom_mask, dom_feats = train_loader.dataset.dataset.tensors

        # The input to one-hot conversion is after the CPMpy assignment takes
        # precedence: x[0] == 4, while all other slots use the lower bound 3.
        self.assertEqual(len(raw_encoder_args), 1)
        raw_values, raw_editable, raw_padding_mask = raw_encoder_args[0]
        expected_raw_values = torch.tensor([[4, 3, 3]]).repeat(synthetic_size, 1)
        expected_editable = torch.tensor([[False, True, True]]).repeat(synthetic_size, 1)
        torch.testing.assert_close(
            solver.instances[0].base_preassigned_vals, torch.tensor([4, 3, 3])
        )
        torch.testing.assert_close(raw_values, expected_raw_values)
        torch.testing.assert_close(raw_editable, expected_editable)
        torch.testing.assert_close(raw_padding_mask, torch.zeros_like(raw_padding_mask)) # TODO: put actual expected

        expected_graph = torch.tensor([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        expected_inputs = torch.zeros(synthetic_size, 3, 3)
        expected_inputs[:, 0, 1] = 1.0  # Value 4 in domain {3, 4, 5}.

        self.assertEqual(len(train_loader.dataset), synthetic_size)
        self.assertEqual(len(test_loader.dataset), 0)
        self.assertEqual(train_loader.batch_size, 2)
        self.assertEqual(inputs.shape, (synthetic_size, 3, 3))
        self.assertEqual(graphs.shape, (synthetic_size, 3, 3))
        self.assertEqual(editable.shape, (synthetic_size, 3))
        self.assertEqual(padding.shape, (synthetic_size, 3))
        self.assertEqual(inputs.shape[0], graphs.shape[0])
        self.assertEqual(inputs.shape[1], graphs.shape[1])
        self.assertEqual(graphs.shape[1:], (inputs.shape[1], inputs.shape[1]))
        self.assertEqual(inputs.shape[2], solver.instances[0].domain_size)
        self.assertEqual(solver.instances[0].base_global_adj_matrix.shape, graphs.shape[1:])
        # The alldifferent constraint involves all 3 variables
        self.assertEqual(solver.instances[0].global_cons["alldifferent"]["rows"].tolist(), [0, 1, 2])
        torch.testing.assert_close(inputs, expected_inputs, check_device=False)
        torch.testing.assert_close(graphs, expected_graph.repeat(synthetic_size, 1, 1), check_device=False)
        torch.testing.assert_close(editable, expected_editable, check_device=False)
        self.assertFalse(padding.any())

    def test_heterogenous_variable_count_proper_padding_mask(self):
        pass # TODO

    def test_heterogenous_variable_count_proper_zeroing_attention(self):
        pass # TODO

    def test_heterogenous_domain_proper_domain_split_and_merging(self):
        pass # TODO

    def test_external_data_cannot_override_cp_values_or_synthetic_dataset_size(self):
        """External conflicts lose to CPMpy assignments and do not trigger synthetic expansion."""
        # The first column deliberately conflicts with x[0] == 4.  The other
        # columns are the domain default, making any accidental overwrite easy
        # to identify in both the raw and one-hot representations.
        supplied_data = torch.tensor([[5, 3, 5], [3, 4, 5]])
        supplied_mask = torch.ones_like(supplied_data, dtype=torch.bool)
        supplied_mask[0][:] = 0 # Try to set dataset values for all variables of 1st instance
        solver, train_loader, test_loader, raw_encoder_args = self._assemble_loaders(
            all_different_model_with_constant(lower_bound=3),
            data=supplied_data,
            variable_mask=supplied_mask,
            hyperparams={
                "batch_size": 2,
                "synthetic_dataset_size": 17,
                "train_proportion": 1.0,
                "val_proportion": 0.0,
                "quad_regularizer_coef": 0,
                "lin_regularizer_coef": 0,
                "loss_dim": 1,
            },
        )
        inputs, graphs, editable, padding, dom_mask, dom_feats = train_loader.dataset.dataset.tensors

        self.assertEqual(len(raw_encoder_args), 1)
        raw_values, raw_editable, raw_padding_mask = raw_encoder_args[0]
        # The first column is set to 4 each time by model, which overrides specified dataset
        expected_raw_values = torch.tensor([[4, 3, 5], [4, 4, 5]])
        expected_editable = torch.tensor([[False, False, False], [False, True, True]])
        torch.testing.assert_close(
            solver.instances[0].base_preassigned_vals, torch.tensor([4, 3, 3])
        )
        torch.testing.assert_close(raw_values, expected_raw_values)
        torch.testing.assert_close(raw_editable, expected_editable)
        torch.testing.assert_close(raw_padding_mask, torch.zeros_like(raw_padding_mask)) # TODO: put proper expected

        expected_inputs = torch.zeros(2, 3, 3)
        expected_inputs[:, 0, 1] = 1.0 # Preassigned 4 for var 0 of all models
        expected_inputs[0, 1, 0] = 1.0 # dataset specifies value 3 (lower bound) for var 1 of model 0
        expected_inputs[0, 2, 2] = 1.0 # dataset specifies value 5 (3rd value) for var 2 of model 0
        # Other variables are set to full 0s in onehot because they are variables according to mask
        expected_graph = torch.tensor([[0, 1, 1], [1, 0, 1], [1, 1, 0]])

        # Supplied data has two examples, so the synthetic size of 17 is ignored.
        self.assertEqual(len(train_loader.dataset), len(supplied_data))
        self.assertEqual(len(test_loader.dataset), 0)
        self.assertEqual(inputs.shape, (2, 3, solver.instances[0].domain_size))
        self.assertEqual(graphs.shape, (2, inputs.shape[1], inputs.shape[1]))
        self.assertEqual(editable.shape, inputs.shape[:2])
        self.assertEqual(padding.shape, inputs.shape[:2])
        self.assertEqual(solver.instances[0].base_global_adj_matrix.shape, graphs.shape[1:])
        # The alldifferent constraint involves all 3 variables
        self.assertEqual(solver.instances[0].global_cons["alldifferent"]["rows"].tolist(), [0, 1, 2])
        torch.testing.assert_close(inputs, expected_inputs, check_device=False)
        torch.testing.assert_close(graphs, expected_graph.repeat(2, 1, 1), check_device=False)
        torch.testing.assert_close(editable, expected_editable, check_device=False)
        self.assertFalse(padding.any())


class TestConstraintModelAndAccuracy(unittest.TestCase):
    """CPMpy constraints must compile to the masks and graphs consumed by training."""

    def test_alldifferent_model_preserves_fixed_values_and_constraint_graphs(self):
        """An AllDifferent clique and a constant assignment produce exact CP metadata."""
        instance = initialized_instance(all_different_model_with_constant())

        self.assertEqual(instance.var_count, 3)
        self.assertEqual(instance.domain_size, 3)
        self.assertEqual(len(instance.constraints), 1)
        # The assignment value[0] == 2 is not a lossy constraint (nor a constraint type), it fixes the variable instead
        self.assertEqual(instance.constraint_types, {"alldifferent"})
        torch.testing.assert_close(instance.base_var_inds, torch.tensor([False, True, True]))
        torch.testing.assert_close(instance.base_preassigned_vals, torch.tensor([2, 1, 1]))
        torch.testing.assert_close(
            instance.base_global_adj_matrix,
            torch.tensor([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
        )
        self.assertEqual(instance.global_cons["alldifferent"]["rows"].tolist(), [0, 1, 2])
        self.assertEqual(instance.edges, {})

    def test_numpy_constants_and_boolean_literals_are_preassignments(self):
        """x == np.int64(k) fixes x like x == k, and so do b == 1 / b == 0, which cpmpy turns into the literals b / ~b."""
        x = intvar(1, 3, shape=3, name="x")
        b = boolvar(shape=2, name="b")
        model = Model(AllDifferent(x), x[0] == np.int64(2), b[0] == 1, b[1] == 0, b[0] | b[1])
        self.assertIs(model.constraints[2], b[0])                    # fixture: cpmpy's rewriting of b == 1 / b == 0
        self.assertIsInstance(model.constraints[3], NegBoolView)
        instance = initialized_instance(model)

        free = dict(zip((v.name for v in instance.var_list), instance.base_var_inds.tolist()))
        values = dict(zip((v.name for v in instance.var_list), instance.base_preassigned_vals.tolist()))
        self.assertEqual({n for n, f in free.items() if not f}, {"x[0]", "b[0]", "b[1]"})
        self.assertEqual((values["x[0]"], values["b[0]"], values["b[1]"]), (2, 1, 0))
        # pre-assignments are fixed inputs, without a loss
        self.assertEqual(instance.constraint_types, {"alldifferent", "or"})
        self.assertEqual(len(instance.constraints), 2)

    def test_equality_to_a_constant_left_by_a_decomposition_is_a_constraint(self):
        """x == K made by a decomposition (here AllEqual) does not pre-assign x: it is an == edge with a loss, checked by the
        accuracy (it used to be dropped, or to crash with a numpy constant)."""
        for constant in (3, np.int64(3)):
            with self.subTest(constant=type(constant).__name__):
                x = intvar(1, 3, shape=2, name="x")
                instance = initialized_instance(Model(x[0] != x[1], AllEqual(x[1], constant)))
                self.assertTrue(instance.base_var_inds.all())
                self.assertEqual(edge_pairs(instance, "==", key=(0, 2)), {(1, 3)})  # rhs of a constant: its value
                instance.set_variables_values(torch.tensor([1, 2]))
                self.assertEqual(instance.get_partial_accuracy(), 0.5)
                instance.set_variables_values(torch.tensor([1, 3]))
                self.assertTrue(instance.get_accuracy())

    def test_literal_left_by_a_decomposition_is_not_supported(self):
        """A lone literal as a constraint, made by a decomposition, fixes a variable that the network can modify."""
        b = boolvar(shape=2, name="b")
        with self.assertRaises(NotSupportedError):
            initialized_instance(Model(b[0] | b[1], AllEqual(b[0], True)))

    def test_gcol_model_creates_creates_correct_graphs(self):
        """Binary inequalities create one edge per constraint, without spurious edges."""
        instance = initialized_instance(graph_coloring_model())
        # constraint-specific edges are not symmetric like the global adjacency matrix,
        # to avoid computing the loss twice
        expected_global = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]])

        self.assertEqual(instance.constraint_types, {"!="})
        self.assertEqual(set(instance.edges["!="]), {(0, 0)})  # only variable-variable edges
        self.assertEqual(edge_pairs(instance, "!="), {(0, 1), (1, 2)})
        self.assertFalse(instance.edges["!="][(0, 0)]["lneg"].any() or instance.edges["!="][(0, 0)]["rneg"].any())
        torch.testing.assert_close(instance.base_global_adj_matrix, expected_global)

    def test_gcol_model_partial_and_full_accuracy(self):
        """Decoded one-hot assignments must agree with CPMpy's Boolean constraints."""
        instance = initialized_instance(graph_coloring_model())
        instance.set_variables_onehot(one_hot(torch.tensor([1, 2, 3])))
        self.assertTrue(instance.get_accuracy())
        self.assertEqual(instance.get_partial_accuracy(), 1.0)

        instance.set_variables_onehot(one_hot(torch.tensor([1, 1, 3])))
        self.assertFalse(instance.get_accuracy())
        self.assertEqual(instance.get_partial_accuracy(), 0.5)

    def test_inequalities_model_creates_creates_correct_graphs(self):
        instance = initialized_instance(inequalities_model())
        expected_global = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) # Global is symmetrical

        self.assertEqual(instance.constraint_types, {"<=", ">"})
        # Edges keep the lhs/rhs order: vars[0] <= vars[1], vars[1] > vars[2]
        self.assertEqual(edge_pairs(instance, "<="), {(0, 1)})
        self.assertEqual(edge_pairs(instance, ">"), {(1, 2)})
        torch.testing.assert_close(instance.base_global_adj_matrix, expected_global)

    def test_inequalities_model_partial_and_full_accuracy(self):
        instance = initialized_instance(inequalities_model())
        instance.set_variables_onehot(one_hot(torch.tensor([2, 2, 1])))
        self.assertTrue(instance.get_accuracy())
        self.assertEqual(instance.get_partial_accuracy(), 1.0)

        instance.set_variables_onehot(one_hot(torch.tensor([3, 2, 1])))
        self.assertFalse(instance.get_accuracy())
        self.assertEqual(instance.get_partial_accuracy(), 0.5)


class TestLossFunctions(unittest.TestCase):
    """The differentiable penalties are checked against small hand calculations."""

    def test_alldifferent_loss_equals_quadratic_cardinality_penalty_and_has_gradient(self):
        """The loss is mean((sum per value - 1)^2), with a usable gradient."""
        predictions = torch.tensor(
            [[[0.9, 0.1, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]]],
            requires_grad=True,
        )
        expected = ((predictions.sum(dim=1) - 1.0) ** 2).mean()

        loss = _alldifferent_loss(predictions, loss_dim=1)
        torch.testing.assert_close(loss, expected)
        self.assertAlmostEqual(loss.item(), (0.8**2 + 0.8**2) / 3, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(predictions.grad).all())
        self.assertGreater(predictions.grad.abs().sum().item(), 0.0)

    def test_notequal_losses_match_dot_product_penalty(self):
        """Violation of != on pairs (and on the edges of adjacency matrices): each pair counted once, hand-computed targets."""
        pairs = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ],
            requires_grad=True,
        )
        target = (0 + 1)
        self.assertAlmostEqual(pair_violation("!=", pairs, loss_dim=1).item(), target, places=7)
        self.assertAlmostEqual(pair_violation("!=", pairs, loss_dim=2).item(), target, places=7)

        pairs = torch.tensor(
            [
                [[0.7, 0.3, 0.0], [0.7, 0.2, 0.1]],
            ],
            requires_grad=True,
        )
        target = (0.49 ** 1 + 0.06 ** 1 + 0)
        target_dim1 = (0.7+0.7-1) + 0 + 0
        self.assertAlmostEqual(pair_violation("!=", pairs, loss_dim=1).item(), target_dim1, places=7)
        self.assertAlmostEqual(pair_violation("!=", pairs, loss_dim=2).item(), target, places=7)

        assignments = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.6, 0.4, 0.0], [0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.7, 0.0]],
                [[1.0, 0.0, 0.0], [0.6, 0.2, 0.2], [0.5, 0.25, 0.25]],
            ]
        )
        adjacency = torch.tensor(
            [
                [[0, 1, 0], [0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 1], [0, 0, 0]],
                [[0, 1, 1], [0, 0, 1], [0, 0, 0]],
            ]
        )
        target = ((0.6 * 1) + (0.7 * 1) + (0.6 * 1 + 0.5 * 1 + 0.6 * 0.5 + 0.2 * 0.25 + 0.2 * 0.25))
        target_dim1 = ((0.6 + 1 - 1) + (0.7 + 1 - 1) + (0.6 + 1 - 1) + (0.5 + 1 - 1) + (0.6 + 0.5 - 1) + (0) + (0)) # Last two zeros are caused by relu(0.2+0.25-1)=0, etc.
        self.assertAlmostEqual(pair_violation("!=", assignments, loss_dim=1, adjacency=adjacency).item(), target_dim1, places=6)
        self.assertAlmostEqual(pair_violation("!=", assignments, loss_dim=2, adjacency=adjacency).item(), target, places=6)

    def test_notequal_losses_when_correct(self):
        target = 0.0

        correct_assignments = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            ]
        )
        adjacency = torch.tensor(
            [
                [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
                [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
            ]
        )
        pairs = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            ],
        )
        for loss_dim in (0, 1, 2):
            self.assertAlmostEqual(pair_violation("!=", correct_assignments, loss_dim, adjacency=adjacency).item(), target, places=7)
            self.assertAlmostEqual(pair_violation("!=", pairs, loss_dim).item(), target, places=7)

    def test_inequalities_losses_correct_masks(self):
        count = torch.sum(get_inequality_loss_mask('<', 4))
        self.assertEqual(count, 10)
        count = torch.sum(get_inequality_loss_mask('>', 4))
        self.assertEqual(count, 10)
        count = torch.sum(get_inequality_loss_mask('<=', 4))
        self.assertEqual(count, 6)
        count = torch.sum(get_inequality_loss_mask('>=', 4))
        self.assertEqual(count, 6)

        count = torch.sum(get_inequality_loss_mask('>=', 4) * get_inequality_loss_mask('<=', 4))
        self.assertEqual(count, 0)

        count = torch.sum(get_inequality_loss_mask('>', 4) * get_inequality_loss_mask('<', 4))
        self.assertEqual(count, 4)


    def test_inequalities_losses_match_ext_product_penalty(self):
        """Violation of the ordered comparisons on pairs, with independent operands (loss_dim 2): hand-computed targets."""

        assignments = torch.tensor(
            [
                [[0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0]],
                [[1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0]],
            ]
        )
        target = 1 + 1 + 1 + 0
        self.assertAlmostEqual(pair_violation(">=", assignments, loss_dim=2).item(), target, places=7)

        assignments = torch.tensor(
            [
                [[0.0, 0.0, 1.0],
                [0.0, 0.5, 0.5]],
                [[0.3, 0.3, 0.4],
                [0.1, 0.5, 0.4]],
                [[0.4, 0.2, 0.4],
                [0.5, 0.2, 0.3]],
                [[0.5, 0.5, 0.0],
                [0.5, 0.5, 0.0]],
            ]
        )
        target = (0.5 * 1) + (0.3 + 0.3*0.9 + 0.4*0.4) + (0.4 + 0.2*0.5 + 0.4*0.3) + (1-0.25)
        self.assertAlmostEqual(pair_violation(">", assignments, loss_dim=2).item(), target, places=6)

        assignments = torch.tensor(
            [
                [[0.0, 0.5, 0.5, 0.0],
                [1.0, 0.0, 0.0, 0.0]],
                [[0.0, 0.8, 0.15, 0.05],
                [0.0, 0.0, 0.0, 1.0]],
                [[0.0, 0.1, 0.6, 0.3],
                [0.2, 0.0, 0.3, 0.5]],
                [[0.25, 0.25, 0.25, 0.25],
                [0.25, 0.25, 0.25, 0.25]],
            ]
        )
        target = 1 + 0.05 + (0.2 + 0.9*0.3 + 0.3*0.5) + 0.0625*10
        self.assertAlmostEqual(pair_violation("<", assignments, loss_dim=2).item(), target, places=6)


    def test_inequalities_losses_when_correct(self):
        """Every pair of values with positive mass satisfies the comparison: no violation, whatever the coupling (loss_dim)."""
        target = 0.0

        correct_assignments = torch.tensor(
            [
                [[0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0]],
                [[1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0]],
            ]
        )
        for loss_dim in (0, 1, 2):
            self.assertAlmostEqual(pair_violation("<=", correct_assignments, loss_dim).item(), target, places=7)

        correct_assignments = torch.tensor(
            [
                [[0.0, 0.5, 0.5, 0.0],
                [1.0, 0.0, 0.0, 0.0]],
                [[0.0, 0.8, 0.15, 0.05],
                [1.0, 0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.7, 0.3],
                [0.0, 1.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.5, 0.5],
                [0.5, 0.5, 0.0, 0.0]],
            ]
        )
        for loss_dim in (0, 1, 2):
            self.assertAlmostEqual(pair_violation(">", correct_assignments, loss_dim).item(), target, places=7)

    def test_parallel_notequal_loss_e2e_by_batch(self):
        instances = initialized_instances(*[graph_coloring_model() for _ in range(3)])
        predictions = one_hot(torch.tensor([[1, 1, 3], [1, 2, 2], [1, 2, 3]]))

        # Instance 1 violates color[0] != color[1]; instance 2 violates color[1] != color[2].
        for loss_dim in (0, 1, 2):
            # Sequential: the 3 assignments as 3 copies of one instance
            X, P = augmented(predictions, instances[0])
            with patch.object(criterion, "PARALLELIZABLE_CONSTRAINTS_ADJ", set()):
                self.assertAlmostEqual(calculate_sequential_loss(X, instances[0], loss_dim, bool_probs=P).item(), (1.0 + 1.0), places=6)
            # Parallel: one assignment per instance
            aug_preds = [augmented(p.unsqueeze(0), inst) for p, inst in zip(predictions, instances)]
            self.assertAlmostEqual(calculate_parallel_loss(aug_preds, instances, loss_dim).item(), (1.0 + 1.0), places=6)
            # Parallel: the 3 assignments as 3 copies of one instance
            self.assertAlmostEqual(calculate_parallel_loss([(X, P)], instances[:1], loss_dim).item(), (1.0 + 1.0), places=6)

    def test_parallel_inequalities_loss_e2e_by_batch(self):
        instances = initialized_instances(*[inequalities_model() for _ in range(3)])

        predictions = [
            one_hot(torch.tensor([[1, 1, 3], [3, 2, 2], [1, 2, 1]])),
            torch.tensor([[[0.0, 0.0, 1.0],
                        [0.0, 0.5, 0.5],
                        [0.5, 0.4, 0.1]],
                        [[0.3, 0.3, 0.4],
                        [0.1, 0.5, 0.4],
                        [0.1, 0.3, 0.6]],
                        [[0.5, 0.5, 0.0],
                        [0.5, 0.5, 0.0],
                        [0.6, 0.3, 0.1]]]),
        ]
        
        targets = [
            (1.0 + 2.0 + 0.0),
            (0.5 * 1) + (0.5*0.5 + 0.1*0.5) +
            (0.3*0.1 + 0.4*0.6) + (0.1 + 0.5*0.9 + 0.4*0.6) +
            (0.5*0.5) + (0.5 + 0.5*0.4)
        ]
        
        # The hand-computed fractional target is a product (independent operands): loss_dim=2 only. One-hot: every loss_dim.
        for pred, targ, loss_dims in zip(predictions, targets, ((0, 1, 2), (2,))):
            for loss_dim in loss_dims:
                aug_preds = [augmented(p.unsqueeze(0), inst) for p, inst in zip(pred, instances)]
                self.assertAlmostEqual(calculate_parallel_loss(aug_preds, instances, loss_dim=loss_dim).item(), targ, places=6)
                X, P = augmented(pred, instances[0])
                with patch.object(criterion, "PARALLELIZABLE_CONSTRAINTS_ADJ", set()):
                    self.assertAlmostEqual(calculate_sequential_loss(X, instances[0], loss_dim=loss_dim, bool_probs=P).item(), targ, places=6)

    def test_sequential_loss_evaluates_alldifferent_from_instances(self):
        instance = initialized_instance(all_different_model_with_constant())

        predictions = one_hot(torch.tensor([[1, 1, 3]]))
        target = (1.0 ** 2 + 1.0 ** 2) / 3
        sequential_res = calculate_sequential_loss(augmented(predictions, instance)[0], instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), target)

        predictions = one_hot(torch.tensor([[2, 1, 3]]))
        target = 0.0
        sequential_res = calculate_sequential_loss(augmented(predictions, instance)[0], instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), target)

        # The loss is summed over copies (like every other constraint loss), not averaged
        predictions = one_hot(torch.tensor([[1, 1, 3], [2, 1, 3], [1, 1, 3]]))
        target = 2 * (1.0 ** 2 + 1.0 ** 2) / 3
        sequential_res = calculate_sequential_loss(augmented(predictions, instance)[0], instance, loss_dim=1)
        self.assertAlmostEqual(sequential_res.item(), target, places=6)

    def test_alldifferent_loss_precise(self):
        # TODO: test parallel when implemented for AllDifferent
        # instance = initialized_instance(all_different_model())
        predictions = torch.tensor([
            [[0.9, 0.1, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]],
            ])
        emb_dim = predictions.shape[-1]
        target = (0.8 ** 2 + 0.8 ** 2) / emb_dim

        sequential_res = _alldifferent_loss(predictions, loss_dim=1)
        # TODO: test parallel when implemented for AllDifferent
        # parallel_res = calculate_parallel_loss(predictions, [instance])
        torch.testing.assert_close(sequential_res.item(), target)
        # torch.testing.assert_close(parallel_res.item(), target)
        
    def test_alldifferent_loss_when_correct(self):
        """AllDifferent-only when prediction correct."""
        # TODO: test parallel when implemented for AllDifferent
        # instance = initialized_instance(all_different_model())
        predictions = torch.tensor([
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            ])
        target = 0.0

        sequential_res = _alldifferent_loss(predictions, loss_dim=1)
        # TODO: test parallel when implemented for AllDifferent
        # parallel_res = calculate_parallel_loss(predictions, [instance])
        torch.testing.assert_close(sequential_res.item(), target)
        # torch.testing.assert_close(parallel_res.item(), target)

        # instance = initialized_instance(all_different_model())
        predictions = one_hot(torch.tensor([[2, 1, 3]]))
        target = 0.0
        sequential_res = _alldifferent_loss(predictions, loss_dim=1)
        # TODO: test parallel when implemented for AllDifferent
        # parallel_res = calculate_parallel_loss(predictions, [instance])
        torch.testing.assert_close(sequential_res.item(), target)
        # torch.testing.assert_close(parallel_res.item(), target)

    def test_alldifferent_loss_with_more_values_than_arguments(self):
        """2 arguments, 3 values: sum over the values of ReLU(c - 1) + c * |1 - c|, c the expected count of each value."""
        predictions = torch.tensor([[[0.9, 0.1, 0.0], [0.9, 0.1, 0.0]]], requires_grad=True)
        loss = _alldifferent_loss(predictions, loss_dim=1)  # counts (1.8, 0.2, 0)
        self.assertAlmostEqual(loss.item(), 0.8 + 1.8 * 0.8 + 0.2 * 0.8, places=6)
        loss.backward()
        self.assertGreater(predictions.grad.abs().sum().item(), 0.0)
        # one-hot: 0 when different (a value left unused), 3 when a value is taken twice
        distinct = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
        repeated = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]])
        self.assertEqual(_alldifferent_loss(distinct, loss_dim=1).item(), 0.0)
        self.assertEqual(_alldifferent_loss(repeated, loss_dim=1).item(), 3.0)

    def test_global_cardinality_count_loss(self):
        """GCC loss is mean((expected count per value - target count)^2)."""
        instance = initialized_instance(global_cardinality_model(counts=(1, 1, 1)))
        predictions = one_hot(torch.tensor([[1, 1, 3]]))

        expected = (1.0 + 1.0 + 0.0)
        sequential_res = calculate_sequential_loss(augmented(predictions, instance)[0], instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), expected)

        instance = initialized_instance(global_cardinality_model(counts=(2, 1, 0)))
        predictions = one_hot(torch.tensor([[1, 1, 3], [2, 1, 3]]))

        expected = ((0.0 + 1.0 + 1.0) + (1.0 + 0.0 + 1.0))
        sequential_res = calculate_sequential_loss(augmented(predictions, instance)[0], instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), expected)

        instance = initialized_instance(global_cardinality_model(counts=(0, 3, 0)))
        predictions = one_hot(torch.tensor([[2, 1, 3]]))

        expected = (1.0 + 2.0 + 1.0)
        sequential_res = calculate_sequential_loss(augmented(predictions, instance)[0], instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), expected)

    def test_global_cardinality_count_loss_when_correct(self):
        """GCC loss is zero when the assignment matches all target counts."""
        target = 0.0

        instance = initialized_instance(global_cardinality_model(counts=(1, 1, 1)))
        predictions = one_hot(torch.tensor([[2, 1, 3]]))
        sequential_res = calculate_sequential_loss(augmented(predictions, instance)[0], instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), target)

        instance = initialized_instance(global_cardinality_model(counts=(2, 1, 0)))
        predictions = one_hot(torch.tensor([[2, 1, 1]]))
        sequential_res = calculate_sequential_loss(augmented(predictions, instance)[0], instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), target)

    def test_global_cardinality_count_loss_precise(self):
        predictions = torch.tensor([
            [[0.7, 0.3], [0.2, 0.8], [0.0, 1.0]],
            ])
        occ = torch.tensor([2, 0])
        inds = torch.tensor([True, False])
        target = abs(2 - (0.7 + 0.2 + 0.0))

        sequential_res = _cardinality_loss(predictions, occ, ~inds)
        torch.testing.assert_close(sequential_res.item(), target)

    def test_global_cardinality_count_partial_domain(self):
        variables = intvar(0, 2, shape=4, name="vars")
        values = [0, 2]
        occurences = [3, 0]
        model = Model(GlobalCardinalityCount(variables, values, list(occurences)))

        instance = initialized_instance(model)
        predictions = one_hot(torch.tensor([[1, 1, 2, 2], [0, 0, 1, 0]]), lower_bound=0)

        expected = ((3.0 + 0.0 + 2.0) + 0.0)
        sequential_res = calculate_sequential_loss(augmented(predictions, instance)[0], instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), expected)


class TestTensorAndModelContracts(unittest.TestCase):
    """Model I/O contracts protect training from silent tensor-layout mistakes."""

    def test_list_to_onehot_preserves_fixed_values_and_blanks_editable_values(self):
        """Known values remain one-hot; variables selected for updates become all zero."""
        solver = CPM_consformer()
        solver += graph_coloring_model().constraints
        values = torch.tensor([[1, 2, 3], [3, 1, 2]])
        editable = torch.tensor([[True, False, True], [False, False, True]])

        encoded = solver.list_to_onehot(values, editable)
        expected = one_hot(values)
        expected[editable] = 0.0
        self.assertEqual(encoded.shape, (2, 3, 3))
        torch.testing.assert_close(encoded, expected)

    def test_list_to_onehot_supports_masked_domains_with_nonunit_lower_bound(self):
        """Generic models with domains such as {3, 4, 5} encode masked inputs safely."""
        solver = CPM_consformer()
        solver += all_different_model_with_constant(lower_bound=3).constraints
        values = torch.tensor([[3, 4, 5]])
        editable = torch.tensor([[True, False, True]])

        encoded = solver.list_to_onehot(values, editable)
        expected = one_hot(values, lower_bound=3)
        expected[editable] = 0.0
        torch.testing.assert_close(encoded, expected)

    def test_forward_has_expected_shapes_normalized_updates_and_fixed_values(self):
        """One Transformer pass preserves fixed inputs and emits valid distributions and attention."""
        torch.manual_seed(7)
        model = small_consformer()
        inputs = one_hot(torch.tensor([[1, 2, 3], [3, 2, 1]]))
        graph = torch.tensor(
            [
                [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
                [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
            ]
        )
        editable = torch.tensor([[True, False, True], [False, True, True]])
        padding = torch.zeros(2, 3, dtype=torch.bool)

        predictions, logits, attention = model(inputs, graph, editable, log_attn=True, padding_mask=padding)

        self.assertEqual(predictions.shape, (2, 3, 3))
        self.assertEqual(logits.shape, (2, 3, 3))
        self.assertEqual(len(attention), 1)
        self.assertEqual(attention[0].shape, (2, 1, 3, 3))
        self.assertTrue(torch.isfinite(predictions).all())
        torch.testing.assert_close(predictions[~editable], inputs[~editable])
        torch.testing.assert_close(
            predictions[editable].sum(dim=-1), torch.ones(int(editable.sum()))
        )

        logits.square().mean().backward()
        self.assertGreater(model.head.weight.grad.abs().sum().item(), 0.0)


class TestHeterogeneousDomainTraining(unittest.TestCase):
    """
    The merged domain is ``[1, 5]``.  Rows respectively represent
    ``[1, 2]``, ``[2, 4]``, and ``[3, 5]``; dimensions outside each interval
    are forbidden even though another variable can use them.
    """

    @staticmethod
    def _expected_domain_mask():
        return torch.tensor(
            [
                [0.0, 0.0, float("-inf"), float("-inf"), float("-inf")],
                [float("-inf"), 0.0, 0.0, 0.0, float("-inf")],
                [float("-inf"), float("-inf"), 0.0, 0.0, 0.0],
            ]
        )

    @staticmethod
    def _expected_domain_features():
        return torch.tensor(
            [
                [(1 - 1)/4, (2 - 1)/4, (2 - 1)/4, 0.0],
                [(2 - 1)/4, (4 - 1)/4, (4 - 2)/4, 0.0],
                [(3 - 1)/4, (5 - 1)/4, (5 - 3)/4, 0.0],
            ]
        )

    def assert_probability_support_is_valid(self, values, domain_mask):
        """Assert normalized categorical rows have no mass outside their interval."""
        expanded_mask = domain_mask.expand_as(values)
        forbidden_values = values.masked_select(torch.isneginf(expanded_mask))
        torch.testing.assert_close(forbidden_values, torch.zeros_like(forbidden_values))
        torch.testing.assert_close(
            values.sum(dim=-1), torch.ones_like(values.sum(dim=-1))
        )

    def test_merged_domain_mask_preserves_each_variable_interval(self):
        """Instance construction embeds unequal CPMpy intervals in one shared axis."""
        model = heterogeneous_domain_model()
        instance = initialized_instance(model, merged_domain=(1, 5))

        self.assertEqual([(var.lb, var.ub) for var in instance.var_list], [(1, 2), (2, 4), (3, 5)])
        self.assertEqual((instance.domain_lbs_list), [1, 2, 3])
        self.assertEqual((instance.domain_ubs_list), [2, 4, 5])
        self.assertEqual(instance.merged_domain_min, 1)
        self.assertEqual(instance.merged_domain_size, 5)
        self.assertEqual(instance.base_preassigned_vals.tolist(), [1, 2, 3])
        torch.testing.assert_close(instance.get_domain_onehot_masks(), self._expected_domain_mask())
        torch.testing.assert_close(instance.get_domain_features(), self._expected_domain_features())

    def test_solver_training_assembly_keeps_per_variable_domain_mask(self):
        """Dataset creation retains the exact mask and only encodes allowed fixed values."""
        solver = CPM_consformer()
        expected_domain_mask = self._expected_domain_mask()
        expected_domain_features = self._expected_domain_features()

        with tempfile.TemporaryDirectory() as output_dir, patch(
            "cpmpy.solvers.consformer.build_trainer"
        ) as build_trainer:
            build_trainer.return_value.train.return_value = {}
            solver.train(
                [heterogeneous_domain_model(fix_first_variable=True)],
                hyperparams={
                    "batch_size": 2,
                    "synthetic_dataset_size": 2,
                    "train_proportion": 1.0,
                    "val_proportion": 0.0,
                    "domain_encoding": "basic",
                    "quad_regularizer_coef": 0,
                    "lin_regularizer_coef": 0,
                    "loss_dim": 1,
                },
                model_save_path=output_dir,
            )

            merged_domain_size = build_trainer.call_args.args[0]
            inputs, _, editable, padding, domain_mask, dom_feats = (
                build_trainer.call_args.args[1].dataset.dataset.tensors
            )

        expected_inputs = torch.zeros(2, 3, 5)
        expected_inputs[:, 0, 0] = 1.0  # ``hetero_first == 1``.
        expected_editable = torch.tensor([[False, True, True]]).repeat(2, 1)

        self.assertEqual(merged_domain_size, 5)
        self.assertEqual(inputs.shape, (2, 3, 5))
        torch.testing.assert_close(inputs, expected_inputs, check_device=False)
        torch.testing.assert_close(editable, expected_editable, check_device=False)
        torch.testing.assert_close(
            domain_mask, expected_domain_mask.repeat(2, 1, 1), check_device=False
        )
        torch.testing.assert_close(
            dom_feats, expected_domain_features.repeat(2, 1, 1), check_device=False
        )
        self.assertFalse(padding.any())

    def test_trainer_masks_random_initialization_and_every_refinement_then_updates(self):
        """The real train path keeps invalid dimensions empty before and after every model pass."""
        torch.manual_seed(23)
        model = heterogeneous_domain_model()
        instance = initialized_instance(model, merged_domain=(1, 5))
        batch_size = 3
        domain_mask = self._expected_domain_mask().unsqueeze(0).repeat(batch_size, 1, 1)
        dom_feats = self._expected_domain_features().unsqueeze(0).repeat(batch_size, 1, 1)
        inputs = torch.zeros(batch_size, 3, 5)
        graphs = instance.base_global_adj_matrix.unsqueeze(0).repeat(batch_size, 1, 1)
        editable = instance.base_var_inds.unsqueeze(0).repeat(batch_size, 1)
        padding = torch.zeros(batch_size, 3, dtype=torch.bool)
        consformer = small_consformer(domain_size=5, model_class=RecordingConsFormer)
        before = consformer.head.weight.detach().clone()
        trainer = Trainer(
            model=consformer,
            device=(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
            train_loader=DataLoader(
                TensorDataset(inputs, graphs, editable, padding, domain_mask, dom_feats), batch_size=batch_size
            ),
            has_labels=False,
            test_loader=None,
            optimizer=torch.optim.Adam(consformer.parameters(), lr=1e-2),
            num_epochs=1,
            acc_in_train=False,
            hyperparams={"assignment_augment_factor": 1, "batch_size": batch_size, "domain_encoding": "no", "quad_regularizer_coef": 0, "lin_regularizer_coef": 0, "loss_dim": 1},
            train_cpm_instances=[instance],
        )

        loss, metrics = trainer._run_single_batch(
            (inputs, graphs, editable, padding, domain_mask, dom_feats),
            [instance],
            is_train=True,
            iters=2,
            epoch_stats={},
        )

        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertGreater(loss, 0.0)
        self.assertEqual(metrics, {})
        self.assertFalse(torch.equal(before, consformer.head.weight.detach()))
        self.assertEqual(len(consformer.forward_inputs), 2)
        self.assertEqual(len(consformer.forward_outputs), 2)
        for recorded_inputs, recorded_outputs in zip(
            consformer.forward_inputs, consformer.forward_outputs
        ):
            self.assert_probability_support_is_valid(recorded_inputs, domain_mask)
            self.assert_probability_support_is_valid(recorded_outputs, domain_mask)


class TestMetricsAndTrainer(unittest.TestCase):
    """Accuracy aggregation and a complete optimizer step are tested independently."""

    def test_label_and_constraint_accuracy_count_correct_items(self):
        """Metrics report the numerator and denominator expected by epoch aggregation."""
        instance = initialized_instance(graph_coloring_model())
        predictions = one_hot(torch.tensor([[1, 2, 3], [1, 1, 2]]))
        labels = one_hot(torch.tensor([[1, 2, 3], [1, 2, 3]]))
        editable = torch.tensor([[True, False, True], [True, False, True]])

        constraint_accuracy, batch_size = calculate_accuracy(predictions, instance, editable)[
            "constraint_accuracy"
        ]
        # Three satisfied constraints across two instances, normalized by two constraints per instance.
        self.assertEqual(batch_size, 2)
        self.assertAlmostEqual(constraint_accuracy.item(), (1.0 + 1.0 / 2), places=7)

        correct_cells, solved_instances, label_batch_size = get_label_accuracy(predictions, labels, editable)
        self.assertEqual(correct_cells.item(), 3)
        self.assertEqual(solved_instances.item(), 1)
        self.assertEqual(label_batch_size, 2)

    def test_trainer_updates_parameters_for_a_tiny_graph_coloring_batch(self):
        """An actual ConsFormer, CP loss, backward pass, and optimizer step all execute together."""
        # loss_dim 2 (product): with loss_dim 1, the != loss of near-uniform predictions saturates at 0 (relu), by design,
        # which leaves nothing to check here.
        torch.manual_seed(11)
        instance = initialized_instance(graph_coloring_model())
        inputs = one_hot(torch.tensor([[1, 1, 3], [1, 2, 2]]))
        inputs_alt = one_hot(torch.tensor([[1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2]]))
        graphs = instance.base_global_adj_matrix.unsqueeze(0).repeat(2, 1, 1)
        graphs_alt = instance.base_global_adj_matrix.unsqueeze(0).repeat(12, 1, 1)
        editable = instance.base_var_inds.unsqueeze(0).repeat(2, 1)
        editable_alt = instance.base_var_inds.unsqueeze(0).repeat(12, 1)
        padding = torch.zeros(2, 3, dtype=torch.bool)
        padding_alt = torch.zeros(12, 3, dtype=torch.bool)
        dom_mask = torch.zeros(2, 3, 3, dtype=torch.bool)
        dom_mask_alt = torch.zeros(12, 3, 3, dtype=torch.bool)
        dom_feats = torch.zeros(2, 3, 3, dtype=torch.bool)
        dom_feats_alt = torch.zeros(12, 3, 3, dtype=torch.bool)
        loader = DataLoader(TensorDataset(inputs, graphs, editable, padding, dom_mask, dom_feats), batch_size=2)
        loader_alt = DataLoader(TensorDataset(inputs_alt, graphs_alt, editable_alt, padding_alt), batch_size=2)
        model = small_consformer()
        before = model.head.weight.detach().clone()

        trainer = Trainer(
            model=model,
            device=(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
            train_loader=loader,
            has_labels=False,
            test_loader=None,
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-2),
            num_epochs=1,
            acc_in_train=False,
            hyperparams={"assignment_augment_factor": 1, "batch_size": 2, "domain_encoding": "no", "quad_regularizer_coef": 0, "lin_regularizer_coef": 0, "loss_dim": 2},
            train_cpm_instances=[instance],
        )
        trainer_alt = Trainer(
            model=model,
            device=(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
            train_loader=loader_alt,
            has_labels=False,
            test_loader=None,
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-2),
            num_epochs=1,
            acc_in_train=False,
            hyperparams={"assignment_augment_factor": 8, "batch_size": 10, "domain_encoding": "no", "quad_regularizer_coef": 0, "lin_regularizer_coef": 0, "loss_dim": 2},
            train_cpm_instances=[instance],
        )

        val_loss, val_metrics = trainer._run_single_batch(
            (inputs, graphs, editable, padding, dom_mask, dom_feats), [instance], is_train=False, epoch_stats={}
        )

        self.assertGreater(val_loss, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(val_loss)))
        self.assertTrue(type(val_metrics) == type({}) and 'constraint_accuracy' in val_metrics)
        # Weights should not change for validation batch
        self.assertTrue(torch.equal(before, model.head.weight.detach()))

        train_loss, metrics = trainer_alt._run_single_batch(
            (inputs_alt, graphs_alt, editable_alt, padding_alt, dom_mask_alt, dom_feats_alt), [instance], is_train=True, epoch_stats={}
        )

        self.assertGreater(train_loss, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(train_loss)))
        self.assertEqual(metrics, {})
        # Weights should change when training batch
        self.assertFalse(torch.equal(before, model.head.weight.detach()))

        # Loss should be averaged, therefore must be equal despite differences in batch size and augmentation factor
        self.assertAlmostEqual(val_loss, train_loss, places=6)

def mixed_constraints_model(n, with_alldifferent=True):
    """
    Model over n >= 4 variables in [1, 4] mixing every binary constraint type handled by calculate_parallel_loss,
    with all operand kinds: variable/variable, synthetic integer expression, constant, boolean synthetic (reified
    comparisons), and negated boolean literals. Variants with different n have different sizes (dynamic batches).
    """
    x = intvar(1, 4, shape=n, name="x")
    constraints = [x[i] != x[i + 1] for i in range(n - 1)]
    constraints += [
        x[2] < x[0],                            # lhs index > rhs index: checks the lhs/rhs order
        x[1] >= 2,                              # variable vs constant
        5 - x[1] == 3,                          # synthetic integer expression == constant
        x[0] + x[1] <= 2 * x[2],                # synthetic vs synthetic
        x[0] + x[2] != x[1],                    # synthetic vs variable
        (x[0] < x[1]) | (x[2] == 1),            # boolean synthetic variables
        (x[0] == x[1]).implies(x[2] > 2),
        ~(x[0] == 4) & (x[n - 1] != 1),         # negation, and a top-level "and" that cpmpy splits
    ]
    if with_alldifferent:
        constraints.append(AllDifferent(x[n - 3:]))  # sequential loss, mixed with the parallel ones
    return Model(constraints)


def bool_negation_model():
    """Boolean base variables used negated (~b), the only case where edges carry negation flags (lneg / rneg)."""
    x = intvar(1, 4, shape=3, name="y")
    b = boolvar(shape=3, name="b")
    return Model([
        ~b[0] | (x[0] < x[1]),          # negated base var (row of the integer tensor) with a boolean synthetic var
        b[0].implies(~b[1]),            # negated rhs
        (~b[2]) != (x[1] < x[2]),       # != between a negated base var and a boolean synthetic var
        b[1] | ~b[2],
        x[0] != x[2],
    ])


class TestParallelMatchesSequential(unittest.TestCase):
    """
    The parallel loss (edge lists over all instances and all copies at once) must give the same value, and the same
    gradients, as the sequential reference: every constraint of every instance computed one at a time, for every copy.
    Dynamic batches use instances of different sizes, and every batch uses several copies (assignment augmentation).
    """

    LOSS_DIMS = (0, 1, 2)

    def setUp(self):
        torch.manual_seed(1234)

    def random_predictions(self, instance, copies):
        """Fractional predictions (copies, max_var_count, merged_domain_size), restricted to each variable's domain."""
        logits = 3 * torch.randn(copies, instance.max_var_count, instance.merged_domain_size)
        return torch.softmax(logits + instance.get_domain_onehot_masks(), dim=-1)

    def assert_parallel_equals_sequential(self, instances, copies):
        """
        Same loss, and same gradients w.r.t. the logits of the domain-masked softmax (what reaches the model, like in training).
        Not w.r.t. the probabilities: with loss_dim 0 / 1, the couplings of the ordered comparisons have kinks at ties that are
        structural on the simplex (totals of 1, values of probability 0), where the subgradient along directions the softmax
        projects out (total mass of a row, masked values) depends on float rounding, which differs between the two layouts.
        """
        for loss_dim in self.LOSS_DIMS:
            logits = [(3 * torch.randn(copies, inst.max_var_count, inst.merged_domain_size)).requires_grad_(True) for inst in instances]
            preds = [torch.softmax(l + inst.get_domain_onehot_masks(), dim=-1) for l, inst in zip(logits, instances)]
            aug_preds = [augmented(p, inst) for p, inst in zip(preds, instances)]

            parallel = full_loss(aug_preds, instances, loss_dim)
            sequential = sequential_reference_loss(aug_preds, instances, loss_dim)
            self.assertGreater(sequential.item(), 0.0)
            torch.testing.assert_close(parallel, sequential.to(parallel.device), rtol=1e-5, atol=1e-5)

            parallel_grads = torch.autograd.grad(parallel, logits, retain_graph=True)
            sequential_grads = torch.autograd.grad(sequential, logits)
            for g_par, g_seq in zip(parallel_grads, sequential_grads):
                self.assertTrue(torch.isfinite(g_par).all())
                torch.testing.assert_close(g_par, g_seq, rtol=1e-4, atol=1e-5)

    def test_parallel_equals_sequential_dynamic_instances_of_different_sizes(self):
        instances = initialized_instances(*[mixed_constraints_model(n) for n in (4, 5, 6, 5)], bool_negation_model())
        self.assertEqual(len({inst.n_int_rows for inst in instances}), 4)
        has_neg = [bool(e["lneg"].any() or e["rneg"].any()) for g in instances[-1].edges.values() for e in g.values()]
        self.assertTrue(any(has_neg))
        self.assert_parallel_equals_sequential(instances, copies=3)

    def test_parallel_equals_sequential_negated_booleans(self):
        instances = initialized_instances(bool_negation_model(), bool_negation_model())
        self.assert_parallel_equals_sequential(instances, copies=3)

    def test_parallel_equals_sequential_static_instance_many_copies(self):
        instances = initialized_instances(mixed_constraints_model(5))
        self.assert_parallel_equals_sequential(instances, copies=12)

    def test_parallel_equals_sequential_graph_coloring_with_expression(self):
        """Same shape as the graph-coloring problem of main.py: != edges, an assignment and an expression == constant."""
        def gcol(n):
            c = intvar(1, 5, shape=n, name="node")
            return Model([c[i] != c[j] for i in range(n) for j in range(i) if (i * 7 + j * 3) % 4 == 0]
                         + [c[0] == 3, 5 - c[1] == 3])
        instances = initialized_instances(*[gcol(n) for n in (6, 8, 7)])
        self.assertIn("==", instances[0].constraint_types)
        self.assertEqual(instances[0].base_var_inds[0].item(), False)  # c[0] == 3 is an assignment
        self.assert_parallel_equals_sequential(instances, copies=4)

    def test_discrete_loss_counts_violated_constraints(self):
        """On one-hot assignments, the loss of every binary constraint is 1 if violated else 0, for every loss_dim."""
        instances = initialized_instances(*[mixed_constraints_model(n, with_alldifferent=False) for n in (4, 6)], bool_negation_model())
        copies = 5
        values = [torch.stack([torch.randint(v.lb, v.ub + 1, (copies,)) for v in inst.var_list], dim=1) for inst in instances]
        expected = 0
        for inst, vals in zip(instances, values):
            for copy_vals in vals:
                for var, v in zip(inst.var_list, copy_vals.tolist()):
                    var._value = v
                expected += sum(0 if c.value() else 1 for c in inst.constraints)
        self.assertGreater(expected, 0)

        aug_preds = [augmented(one_hot(vals, lower_bound=inst.merged_domain_min, domain_size=inst.merged_domain_size), inst)
                     for inst, vals in zip(instances, values)]
        for loss_dim in self.LOSS_DIMS:
            self.assertAlmostEqual(full_loss(aug_preds, instances, loss_dim).item(), expected, places=4)
            self.assertAlmostEqual(sequential_reference_loss(aug_preds, instances, loss_dim).item(), expected, places=4)

    def test_fractional_loss_equals_exact_expected_violations(self):
        """
        With loss_dim=2 (products), on fractional predictions, the loss is the exact expected number of violated
        constraints when the operands of each constraint are independent variables: brute-force expectation over
        every assignment of the constraint's variables. (Moved from the former verification/ scripts.)
        """
        a = [intvar(0, 3, name=f"a{k}") for k in range(1, 5)]
        f = [boolvar(name=f"f{k}") for k in range(1, 5)]
        model = Model([a[0] != a[1], a[2] < a[3], a[0] >= 2, a[1] + a[2] >= a[3], f[0] | ~f[1],
                       f[2].implies(~f[3]), (a[0] > 1) | f[2], a[0] == a[3], ~f[0] | f[3]])
        instance = initialized_instance(model)
        copies = 3
        preds = self.random_predictions(instance, copies)

        expected = 0.0
        lb = instance.merged_domain_min
        for c in range(copies):
            for cons in instance.constraints:
                cons_vars = list(dict.fromkeys(get_variables(cons)))
                dists = [preds[c, instance.var_list.index(v), v.lb - lb: v.ub - lb + 1].tolist() for v in cons_vars]
                for combo in itertools.product(*[range(len(d)) for d in dists]):
                    prob = math.prod(d[k] for d, k in zip(dists, combo))
                    for v, k in zip(cons_vars, combo):
                        v._value = v.lb + k
                    expected += prob * (0 if cons.value() else 1)

        loss = full_loss([augmented(preds, instance)], [instance], loss_dim=2)
        self.assertAlmostEqual(loss.item(), expected, places=4)

    def test_augmented_predictions_batched_equals_per_copy(self):
        """Building the synthetic variables of A copies at once equals building them copy by copy."""
        instance = initialized_instance(mixed_constraints_model(6))
        preds = self.random_predictions(instance, 7)
        X, P = augmented(preds, instance)
        per_copy = [augmented(preds[a:a + 1], instance) for a in range(preds.shape[0])]
        torch.testing.assert_close(X, torch.cat([x for x, _ in per_copy]))
        torch.testing.assert_close(P, torch.cat([p for _, p in per_copy]))
        # synthetic integer variables are distributions, boolean ones probabilities
        torch.testing.assert_close(X.sum(-1), torch.ones(X.shape[:2]))
        self.assertTrue(((P >= 0) & (P <= 1 + 1e-6)).all())

    @staticmethod
    def trainer_batch(instances, batch_size=None):
        """Trainer inputs as assembled by CPM_consformer.train: synthetic data (every variable editable, so randomly
        initialized by the trainer), one row per instance (dynamic), or batch_size rows of the single instance (static)."""
        rows = batch_size if batch_size is not None else 1
        def stack(tensors):
            return torch.cat([t.unsqueeze(0).repeat(rows, *([1] * t.dim())) for t in tensors])
        max_var_count, domain_size = instances[0].max_var_count, instances[0].merged_domain_size
        padding = torch.zeros(len(instances), max_var_count, dtype=torch.bool)
        for i, inst in enumerate(instances):
            padding[i, inst.var_count:] = True
        inputs = torch.zeros(len(instances) * rows, max_var_count, domain_size)
        graphs = stack([inst.base_global_adj_matrix for inst in instances])
        editable = stack([inst.base_var_inds for inst in instances])
        padding = padding.repeat_interleave(rows, dim=0)
        domain_mask = stack([inst.get_domain_onehot_masks() for inst in instances])
        dom_feats = torch.zeros(len(instances) * rows, max_var_count, 4)
        return inputs, graphs, editable, padding, domain_mask, dom_feats

    def assert_trainer_loss_matches_reference(self, instances, batch, batch_size, augment, loss_dim):
        model = small_consformer(domain_size=instances[0].merged_domain_size, model_class=RecordingConsFormer)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        trainer = Trainer(
            model=model, device=device,
            train_loader=DataLoader(TensorDataset(*batch), batch_size=batch_size),
            has_labels=False, test_loader=None,
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-2), num_epochs=1, acc_in_train=False,
            hyperparams={"assignment_augment_factor": augment, "batch_size": batch_size, "domain_encoding": "no",
                         "quad_regularizer_coef": 0, "lin_regularizer_coef": 0, "loss_dim": loss_dim},
            train_cpm_instances=instances,
        )
        before = model.head.weight.detach().clone()
        loss, _ = trainer._run_single_batch(batch, instances, is_train=True, epoch_stats={})
        self.assertFalse(torch.equal(before, model.head.weight.detach()))  # backward + optimizer step went through

        # Reference: recompute the loss from the model's actual outputs, one (instance, copy) at a time.
        # Copy a of batch row b is at flat index b * augment + a (dynamic), or all rows are copies of the one instance (static).
        n_rows = len(instances) if len(instances) > 1 else 1
        inputs = model.forward_inputs[-1].view(n_rows, -1, *model.forward_inputs[-1].shape[1:])
        outputs = model.forward_outputs[-1].view(n_rows, -1, *model.forward_outputs[-1].shape[1:])
        copies = outputs.shape[1]
        self.assertEqual(copies, (batch_size if len(instances) == 1 else 1) * augment)
        reference = 0.0
        for row, inst in enumerate(instances):
            # every copy of a row has the padding/fixed values of its own instance
            self.assertTrue((inputs[row, :, inst.var_count:] == 0).all())
            for a in range(copies):
                reference += sequential_reference_loss([augmented(outputs[row, a:a + 1], inst)], [inst], loss_dim).item()
            # the random initializations of the copies differ (augmentation does not just repeat one assignment)
            if copies > 1:
                self.assertFalse(torch.equal(inputs[row, 0], inputs[row, 1]))
        reference /= n_rows * copies
        self.assertAlmostEqual(loss, reference, places=4)

    def test_trainer_loss_matches_sequential_reference_dynamic_augmented(self):
        instances = initialized_instances(*[mixed_constraints_model(n) for n in (4, 6, 5)])
        for loss_dim in self.LOSS_DIMS:
            self.assert_trainer_loss_matches_reference(instances, self.trainer_batch(instances), batch_size=3, augment=4, loss_dim=loss_dim)

    def test_trainer_loss_matches_sequential_reference_static_augmented(self):
        instances = initialized_instances(mixed_constraints_model(5))
        for loss_dim in self.LOSS_DIMS:
            self.assert_trainer_loss_matches_reference(instances, self.trainer_batch(instances, batch_size=4), batch_size=4, augment=3, loss_dim=loss_dim)

    def test_solver_training_runs_dynamic_augmented(self):
        """Full CPM_consformer.train path, dynamic instances of different sizes, several batches, augment factor > 1."""
        models = [mixed_constraints_model(n) for n in (4, 5, 6, 4, 5, 6, 4)]  # 7 models: last batch is incomplete
        hyperparams = {"loss_dim": 2, "quad_regularizer_coef": 0.0, "lin_regularizer_coef": 0.0, "batch_size": 3,
                       "assignment_augment_factor": 3, "epochs": 2, "rpe": "mask", "ape_dim": 1, "layer_count": 1,
                       "train_proportion": 1.0, "val_proportion": 0.0, "learning_rate": 1e-3}
        with tempfile.TemporaryDirectory() as output_dir:
            CPM_consformer().train(models, hyperparams=hyperparams, model_save_path=f"{output_dir}/model")
            with open(f"{output_dir}/model/train_logs.json") as f:
                import json
                losses = json.load(f)["train_loss"]
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(torch.isfinite(torch.tensor(losses))))

    @staticmethod
    def solvable_expression_model():
        """Satisfiable model with ordered comparisons, sums and a clause (synthetic variables)."""
        x = intvar(1, 3, shape=3, name="se")
        return Model([x[0] + x[1] <= x[2] + 2, x[0] < x[1], (x[1] > x[2]) | (x[0] == 2)])

    def test_train_then_solve_with_final_metrics(self):
        """Evaluation path of main.py: train, then CPM_consformer.solve on the saved model, with the final loss variants printed
        (PRINT_FINAL_EVAL_METRICS: argmax-ed prediction through the builder and the losses, for every loss_dim)."""
        hyperparams = {"loss_dim": 1, "use_nested_loss_dim": False, "quad_regularizer_coef": 0.0, "lin_regularizer_coef": 0.0,
                       "batch_size": 2, "assignment_augment_factor": 1, "epochs": 1, "rpe": "mask", "ape_dim": 1, "layer_count": 1,
                       "train_proportion": 1.0, "val_proportion": 0.0, "learning_rate": 1e-3}
        with tempfile.TemporaryDirectory() as output_dir:
            CPM_consformer().train([self.solvable_expression_model() for _ in range(2)], hyperparams=hyperparams,
                                   model_save_path=f"{output_dir}/model")
            model = self.solvable_expression_model()
            instance_log = {}
            with patch("cpmpy.solvers.consformer.PRINT_FINAL_EVAL_METRICS", True):
                solved = CPM_consformer().solve(model=model, model_path=f"{output_dir}/model_final", max_iters=3,
                                                hyperparams=hyperparams, instance_log=instance_log)
        self.assertIn(solved, (True, False))
        self.assertIn("partial_accuracy", instance_log)

    def test_solve_uses_the_training_domain(self):
        """The network is loaded with the domain it was trained on (merged over the training instances), not with the domain of
        the solved instances: solving only the ones with a narrower domain, and an error on values it was not trained on."""
        def model(lb, ub):
            x = intvar(lb, ub, shape=3, name="td")
            return Model([x[0] != x[1], x[1] + x[2] <= 2 * ub])
        hyperparams = {"loss_dim": 2, "quad_regularizer_coef": 0.0, "lin_regularizer_coef": 0.0, "batch_size": 2, "epochs": 1,
                       "rpe": "mask", "ape_dim": 1, "layer_count": 1, "train_proportion": 1.0, "val_proportion": 0.0}
        with tempfile.TemporaryDirectory() as output_dir:
            CPM_consformer().train([model(2, 3), model(1, 5), model(3, 4)], hyperparams=hyperparams, model_save_path=f"{output_dir}/model")
            args = dict(hyperparams=hyperparams, model_path=f"{output_dir}/model_final", max_iters=2)
            solver = CPM_consformer()
            solver.solve(model=model(2, 3), **args)
            self.assertEqual((solver.instances[-1].merged_domain_min, solver.instances[-1].merged_domain_size), (1, 5))
            for batch_size in (1, 2):
                models = [model(2, 3), model(3, 4)]
                CPM_consformer().solve_batch(models, batch_size=batch_size, **args)
                for m, (lb, ub) in zip(models, ((2, 3), (3, 4))):  # the predicted values stay in the domain of the variables
                    self.assertTrue(all(lb <= v.value() <= ub for v in get_variables(m.constraints)))
            with self.assertRaisesRegex(Exception, "outside of the one the network was trained on"):
                CPM_consformer().solve(model=model(0, 3), **args)

    def test_solve_runs_the_model_in_eval_mode_without_autograd(self):
        """solve(): every forward pass is in eval mode (no dropout, as in the trainer's validation) and in inference mode,
        without autograd (each prediction is the next input: the graph of all the iterations would otherwise be kept alive)."""
        from cpmpy.consformer.model.consformer import build_consformer
        calls = []

        def build(params, model_path):  # untrained model, nothing to load; records the mode of every forward pass
            model = build_consformer(params)
            forward = model.forward
            def recording_forward(*args, **kwargs):
                calls.append((model.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
                return forward(*args, **kwargs)
            model.forward = recording_forward
            return model

        hyperparams = {"rpe": "mask", "ape_dim": 1, "layer_count": 1}
        with patch("cpmpy.solvers.consformer.build_consformer", side_effect=build), \
             patch("cpmpy.solvers.consformer.BREAK_UPON_SOLVE", False):
            CPM_consformer().solve(model=self.solvable_expression_model(), model_path="unused", max_iters=3,
                                   hyperparams=hyperparams, instance_log={})
        self.assertEqual(calls, [(False, False, True)] * 3)

    def test_undecomposed_globals_is_the_only_switch(self):
        """instance.UNDECOMPOSED_GLOBALS alone decides which globals keep their dedicated loss: without "gcc" in it, a gcc model
        is decomposed by cpmpy into primitives, and its solutions still have zero loss (positive on a non-solution)."""
        from cpmpy.consformer import instance as instance_module
        kept = initialized_instance(global_cardinality_model())
        self.assertIn("gcc", kept.constraint_types)
        with patch.object(instance_module, "UNDECOMPOSED_GLOBALS", frozenset({"alldifferent"})):
            model = global_cardinality_model()
            decomposed = initialized_instance(model)
        self.assertNotIn("gcc", decomposed.constraint_types)
        self.assertTrue(decomposed.constraint_types <= criterion.SUPPORTED_CONSTRAINTS_LOSS)
        # solutions by brute force, checked by cpmpy's evaluation of the original gcc (ortools also leaves gcc's count undecomposed)
        solutions = []
        for values in itertools.product(*[range(v.lb, v.ub + 1) for v in decomposed.var_list]):
            for var, val in zip(decomposed.var_list, values):
                var._value = val
            if all(c.value() for c in model.constraints):
                solutions.append(list(values))
        self.assertEqual(len(solutions), 6)  # one of each value among 3 variables: the permutations
        lb, D = decomposed.merged_domain_min, decomposed.merged_domain_size
        for values, zero in ((solutions, True), ([[1, 1, 2]], False)):
            aug = [augmented(one_hot(torch.tensor(values), lower_bound=lb, domain_size=D).double(), decomposed)]
            for loss_dim in self.LOSS_DIMS:
                with self.subTest(solutions=zero, loss_dim=loss_dim):
                    loss = full_loss(aug, [decomposed], loss_dim).item()
                    if zero:
                        self.assertAlmostEqual(loss, 0.0, places=9)
                    else:
                        self.assertGreater(loss, 0.5)

    def test_global_args_repeated_constant_and_expression(self):
        """The losses of alldifferent / gcc count every argument: a repeated variable twice, a constant as a variable taking its
        value, an expression through its synthetic variable. Brute force: zero loss exactly on the solutions (cpmpy's evaluation)."""
        x = intvar(1, 3, shape=2, name="ga")
        models = [(Model(AllDifferent([x[0], x[1], 3])), 2),  # (1, 2), (2, 1)
                  (Model(GlobalCardinalityCount([x[0], x[0], x[1] + 1, 3], [1, 2, 3], [2, 0, 2])), 1)]  # (1, 2)
        for model, n_solutions in models:
            instance = initialized_instance(model)
            self.assertEqual([len(g["const_counts"]) for g in instance.global_cons.values()], [1])
            assignments = [list(v) for v in itertools.product(*[range(v.lb, v.ub + 1) for v in instance.var_list])]
            is_solution = []
            for values in assignments:
                for var, val in zip(instance.var_list, values):
                    var._value = val
                is_solution.append(all(c.value() for c in model.constraints))
            self.assertEqual(sum(is_solution), n_solutions)
            lb, D = instance.merged_domain_min, instance.merged_domain_size
            for values, solution in zip(assignments, is_solution):
                aug = [augmented(one_hot(torch.tensor([values]), lower_bound=lb, domain_size=D).double(), instance)]
                for loss_dim in self.LOSS_DIMS:
                    with self.subTest(model=str(model.constraints[0]), values=values, loss_dim=loss_dim):
                        loss = full_loss(aug, [instance], loss_dim).item()
                        if solution:
                            self.assertAlmostEqual(loss, 0.0, places=9)
                        else:
                            self.assertGreater(loss, 0.1)

    def test_grouped_global_losses_equal_per_constraint_sum(self):
        """The constraints of a global type are computed together (one gather + index_add): same loss and gradient as the sum,
        over each constraint, of its formula on its own rows (different arities, constants, repeated variables), fractional X."""
        x = intvar(1, 4, shape=5, name="gg")
        cons = [AllDifferent(x[:4]), AllDifferent([x[3], x[4], 2, 1]), AllDifferent([x[0], x[0], x[4], 3]),
                GlobalCardinalityCount([x[0], x[1], x[2]], [1, 2], [1, 2]),
                GlobalCardinalityCount([x[2], x[2], x[3], x[4], 4], [3, 4], [2, 1])]
        instance = initialized_instance(Model(cons))
        self.assertEqual({name: len(g["const_counts"]) for name, g in instance.global_cons.items()}, {"alldifferent": 3, "gcc": 2})
        lb, D = instance.aug_merged_domain_min, instance.aug_merged_domain_size
        logits = torch.randn(6, instance.n_int_rows, D, dtype=torch.float64, generator=torch.Generator(device="cpu").manual_seed(0),
                             device="cpu").to(torch.get_default_device()).requires_grad_()
        X = torch.softmax(logits, -1)

        def rows(c):
            scope = c.args[0] if c.name == "gcc" else c.args
            r = [X[:, instance.int_row[a]] if isinstance(a, Expression) else F.one_hot(torch.tensor(a - lb), D).to(X.dtype).expand(6, -1)
                 for a in scope]
            return torch.stack(r, dim=1)

        reference = torch.zeros((), dtype=X.dtype)
        for c in cons:
            if c.name == "alldifferent":
                reference = reference + _alldifferent_loss(rows(c), loss_dim=1)
            else:
                targets, ignore = torch.zeros(D), torch.ones(D, dtype=torch.bool)
                for v, o in zip(c.args[1], c.args[2]):
                    targets[v - lb], ignore[v - lb] = o, False
                reference = reference + _cardinality_loss(rows(c), targets, ignore)
        grouped = calculate_sequential_loss(X, instance, loss_dim=1)
        torch.testing.assert_close(grouped, reference, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(grouped, logits, retain_graph=True)[0],
                                   torch.autograd.grad(reference, logits)[0], rtol=1e-12, atol=1e-12)

    def test_final_loss_variants_zero_on_solutions(self):
        """final_loss_variants: 0 for every loss_dim on a solution found by cpmpy, positive on a violating assignment."""
        model = self.solvable_expression_model()
        instance = initialized_instance(model)
        self.assertTrue(model.solve())
        solution = torch.tensor([[int(v.value()) for v in instance.var_list]])
        violating = solution.clone()
        violating[0, :2] = torch.tensor([instance.var_list[0].ub, instance.var_list[1].lb])  # x0 > x1
        solver = CPM_consformer()
        for values, zero in ((solution, True), (violating, False)):
            preds = one_hot(values, lower_bound=instance.merged_domain_min, domain_size=instance.merged_domain_size)
            losses = solver.final_loss_variants(preds.to(solver.device), instance)
            self.assertEqual(set(losses), {0, 1, 2})
            for loss_dim, loss in losses.items():
                with self.subTest(values=values.tolist(), loss_dim=loss_dim):
                    if zero:
                        self.assertAlmostEqual(loss, 0.0, places=6)
                    else:
                        self.assertGreater(loss, 0.5)


COMPARISON_OPS = {"!=": operator.ne, "==": operator.eq, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def _oracle_quantile(cdf, t):
    return next((i for i, c in enumerate(cdf) if c > t), len(cdf) - 1)


def oracle_joint(a, b, ld):
    """Joint {(i, j): mass} of two pmfs (lists), U ~ Uniform(0, 1) paired as (Q_a(U), Q_b(U)) (0: comonotone),
    (Q_a(U), Q_b(1 - U)) (1: countermonotone), or independent (2). Plain python quantile pairing."""
    if ld == 2:
        return {(i, j): pa * pb for i, pa in enumerate(a) for j, pb in enumerate(b)}
    ca, cb = list(itertools.accumulate(a)), list(itertools.accumulate(b))
    cuts = sorted({0.0, 1.0, *ca, *(cb if ld == 0 else [1 - c for c in cb])})
    joint = {}
    for t0, t1 in zip(cuts, cuts[1:]):
        m = (t0 + t1) / 2
        key = (_oracle_quantile(ca, m), _oracle_quantile(cb, m if ld == 0 else 1 - m))
        joint[key] = joint.get(key, 0.0) + t1 - t0
    return joint


def oracle_pair_loss(name, dist_l, dist_r, loss_dim):
    """
    Independent oracle (plain python, no torch / criterion code) of the loss of one top-level binary constraint,
    from the distributions of its operands: dicts value -> probability. Every type follows loss_dim.
    """
    values = sorted(set(dist_l) | set(dist_r))
    pl = {v: dist_l.get(v, 0.0) for v in values}
    pr = {v: dist_r.get(v, 0.0) for v in values}
    tnorm = {0: min, 1: lambda a, b: max(a + b - 1, 0.0), 2: lambda a, b: a * b}[loss_dim]
    if name == "!=":
        return sum(tnorm(pl[v], pr[v]) for v in values)
    if name == "==":
        return 1 - sum(tnorm(pl[v], pr[v]) for v in values)
    if name in ("<", "<=", ">", ">="):  # mass of the violating value pairs, operands coupled following loss_dim
        joint = oracle_joint([pl[v] for v in values], [pr[v] for v in values], loss_dim)
        return sum(m for (i, j), m in joint.items() if not COMPARISON_OPS[name](values[i], values[j]))
    p_l, p_r = pl.get(1, 0.0), pr.get(1, 0.0)  # boolean operands: probability of being true
    if name == "and":
        return 1 - tnorm(p_l, p_r)
    if name == "or":
        return tnorm(1 - p_l, 1 - p_r)
    if name == "->":
        return tnorm(p_l, 1 - p_r)
    raise ValueError(name)


def single_type_model(cons_type, n):
    """Model over n >= 5 variables using only one constraint type, with varied operand order, constants and negations."""
    if cons_type in COMPARISON_OPS:
        op = COMPARISON_OPS[cons_type]
        x = intvar(1, 4, shape=n, name="x")
        cons = [op(x[0], x[1]), op(x[3], x[1]), op(x[2], x[4]), op(x[n - 1], x[0])]
        if cons_type != "==":  # var == K is an assignment, not a lossy constraint
            cons += [op(x[0], 3), op(x[2], 1)]
        return Model(cons)
    b = boolvar(shape=n, name="b")
    if cons_type == "or":
        return Model([b[0] | b[1], ~b[2] | b[3], b[1] | ~b[0], b[n - 1] | b[4]])
    if cons_type == "->":
        return Model([b[0].implies(b[1]), (~b[2]).implies(b[3]), b[3].implies(~b[1]), b[n - 1].implies(b[4])])
    raise ValueError(cons_type)


class TestLossEquivalencePerConstraint(unittest.TestCase):
    """
    For EVERY constraint type and EVERY loss_dim, the sequential loss functions, the parallel ones (dense adjacency
    helpers and edge-based calculate_parallel_loss), and an independent python oracle must all agree.
    NOTE: "and" never reaches the loss as a top-level constraint (cpmpy splits it), it is only checked at function level.
    """

    LOSS_DIMS = (0, 1, 2)
    MODEL_TYPES = ("!=", "==", "<", "<=", ">", ">=", "or", "->")

    def setUp(self):
        torch.manual_seed(99)

    @staticmethod
    def random_dists(*shape):
        """Fractional distributions over the last dim, with some exact zeros and large masses (so min / relu / product differ)."""
        logits = 3 * torch.randn(*shape)
        logits[torch.rand(*shape) < 0.2] = float("-inf")
        logits[..., 0] = torch.where(torch.isinf(logits[..., 0]), torch.zeros_like(logits[..., 0]), logits[..., 0])
        return torch.softmax(logits, dim=-1)

    def test_boolean_operator_helpers_equal_oracle(self):
        """Probability-level helpers of and / or / -> (as used when building synthetic variables and in the losses)."""
        p, q = torch.rand(20), torch.rand(20)
        for op in ("and", "or", "->"):
            with self.subTest(op=op):
                oracle = [oracle_pair_loss(op, {0: 1 - a, 1: a}, {0: 1 - b, 1: b}, 2) for a, b in zip(p.tolist(), q.tolist())]
                torch.testing.assert_close(_bool_violation(op, p, q, 2), torch.tensor(oracle, dtype=p.dtype))

    def model_level_oracle(self, preds, instances):
        """Oracle of the loss of every constraint, read directly from the base variables' distributions (and constants)."""
        def dist(inst, a, arg):
            if isinstance(arg, numbers.Integral):
                return {int(arg): 1.0}
            neg = isinstance(arg, NegBoolView)
            var = arg._bv if neg else arg
            row = preds[inst_idx[id(inst)]][a, inst.var_list.index(var)].tolist()
            d = {inst.merged_domain_min + k: p for k, p in enumerate(row)}
            return {1 - v: p for v, p in d.items()} if neg else d
        inst_idx = {id(inst): i for i, inst in enumerate(instances)}
        totals = {ld: 0.0 for ld in self.LOSS_DIMS}
        for inst in instances:
            for a in range(preds[0].shape[0]):
                for cons in inst.constraints:
                    for ld in self.LOSS_DIMS:
                        totals[ld] += oracle_pair_loss(cons.name, dist(inst, a, cons.args[0]), dist(inst, a, cons.args[1]), ld)
        return totals

    def test_edge_parallel_loss_equals_sequential_and_oracle_per_constraint_type(self):
        """calculate_parallel_loss == sequential (one constraint at a time) == oracle, per constraint type and loss_dim,
        over a dynamic batch of instances of different sizes, with several copies per instance."""
        copies = 3
        for cons_type in self.MODEL_TYPES:
            instances = initialized_instances(*[single_type_model(cons_type, n) for n in (5, 6, 7)])
            for inst in instances:
                self.assertEqual(inst.constraint_types, {cons_type})
            preds = [self.random_dists(copies, inst.max_var_count, inst.merged_domain_size) for inst in instances]
            preds = [torch.softmax(torch.log(p) + inst.get_domain_onehot_masks(), dim=-1) for p, inst in zip(preds, instances)]
            aug_preds = [augmented(p, inst) for p, inst in zip(preds, instances)]
            oracle = self.model_level_oracle(preds, instances)
            for loss_dim in self.LOSS_DIMS:
                with self.subTest(cons_type=cons_type, loss_dim=loss_dim):
                    parallel = calculate_parallel_loss(aug_preds, instances, loss_dim).item()
                    sequential = sequential_reference_loss(aug_preds, instances, loss_dim).item()
                    self.assertGreater(oracle[loss_dim], 0.0)
                    self.assertAlmostEqual(sequential, oracle[loss_dim], places=4)
                    self.assertAlmostEqual(parallel, oracle[loss_dim], places=4)


class TestSolvedByLoss(unittest.TestCase):
    """criterion.solved_instances (the solved check of SOLVED_CHECK_BY_LOSS): per-instance losses of one-hot assignments."""

    @staticmethod
    def batches():
        """Batches of models whose constraints have an exact loss on one-hot assignments (see LIMITATIONS.md): binary types,
        synthetic variables, clauses of 2 literals, negations, gcc; and alldifferent, with as many arguments as values or
        fewer: alone, in a group mixing both (the values: 0..4), and widened by a synthetic variable of another instance
        (0..8, the batch's augmented domain)."""
        x, y = intvar(0, 4, shape=5, name="ad"), intvar(0, 4, shape=3, name="ad3")
        return [[graph_coloring_model(), inequalities_model(), global_cardinality_model(), bool_negation_model(),
                 mixed_constraints_model(4, with_alldifferent=False), mixed_constraints_model(5, with_alldifferent=False),
                 TestParallelMatchesSequential.solvable_expression_model()],
                [Model(AllDifferent(x), x[0] < x[1]), graph_coloring_model(), inequalities_model(), global_cardinality_model()],
                [Model(AllDifferent(x), x[0] < x[1]), Model(AllDifferent(y))],
                [Model(AllDifferent(x), x[0] < x[1]), Model(intvar(0, 4, name="s") + intvar(0, 4, name="t") == 8)]]

    @staticmethod
    def assignments(model, instance, n_random=30):
        """Values (one row per assignment, in instance.var_list order) of random assignments within the domains, and of
        solutions (by brute force, checked by cpmpy: ortools cannot solve the gcc model). Pre-assigned variables keep their value."""
        lbs, ubs = torch.tensor(instance.domain_lbs_list), torch.tensor(instance.domain_ubs_list)
        rows = [lbs + (torch.rand(len(lbs)) * (ubs - lbs + 1)).long().clamp(max=ubs - lbs) for _ in range(n_random)]
        sols = []
        for values in itertools.product(*[range(lb, ub + 1) for lb, ub in zip(instance.domain_lbs_list, instance.domain_ubs_list)]):
            for var, v in zip(instance.var_list, values):
                var._value = v
            if instance.get_accuracy():
                sols.append(values)
                if len(sols) == 10:
                    break
        rows += [torch.tensor(s) for s in sols]
        fixed = ~instance.base_var_inds[:instance.var_count].cpu()
        return [torch.where(fixed, instance.base_preassigned_vals[:instance.var_count].cpu(), r.cpu()) for r in rows]

    def setUp(self):
        torch.manual_seed(5)

    def test_solved_instances_matches_cpmpy_alone_and_in_a_mixed_batch(self):
        for models in self.batches():
            instances = initialized_instances(*models)
            lb, D, n_max = instances[0].merged_domain_min, instances[0].merged_domain_size, instances[0].max_var_count
            per_instance = [self.assignments(m, inst) for m, inst in zip(models, instances)]
            n_solutions, cache = 0, {}  # cache: the batch's index tensors, built at the first trial and reused (as when solving)
            for trial in range(min(len(a) for a in per_instance)):
                hard, expected = torch.zeros(len(instances), n_max, D), []
                for i, (inst, rows) in enumerate(zip(instances, per_instance)):
                    values = rows[-1 - trial] if trial % 2 else rows[trial]  # alternate random rows and solutions
                    hard[i, :inst.var_count] = one_hot(values.to(hard.device), lower_bound=lb, domain_size=D)
                    for var, v in zip(inst.var_list, values.tolist()):
                        var._value = v
                    expected.append(inst.get_accuracy())
                n_solutions += sum(expected)
                batched = solved_instances(hard, instances).tolist()
                alone = [solved_instances(hard[i:i + 1], [inst]).item() for i, inst in enumerate(instances)]
                self.assertEqual(batched, expected, f"trial {trial}")
                self.assertEqual(alone, expected, f"trial {trial}")
                self.assertEqual(solved_instances(hard, instances, cache).tolist(), expected, f"trial {trial}, cached")
            self.assertEqual(set(cache), {"builder_ops", "edges", "globals"})
            self.assertGreater(n_solutions, 0)  # both verdicts were checked

    def test_detects_the_instances_whose_solutions_can_have_a_positive_loss(self):
        """loss_check_misses_solutions: 3+ literal clause. Not alldifferent with fewer arguments than values (alone, or widened
        by a batch), which has its own loss."""
        x, y, b = intvar(0, 4, shape=5, name="ad"), intvar(0, 4, shape=3, name="ad3"), boolvar(shape=3, name="cl")
        cases = [([Model(AllDifferent(x), x[0] < x[1])], [False]),                     # 5 arguments, values 0..4
                 ([Model(AllDifferent(y))], [False]),                                  # 3 arguments, values 0..4
                 ([Model(AllDifferent(x)), Model(intvar(0, 4, name="s") + intvar(0, 4, name="t") == 8)], [False, False]),  # widened to 0..8
                 ([Model(b[0] | b[1] | b[2])], [True]), ([Model(b[0] | b[1])], [False]), ([graph_coloring_model()], [False])]
        for models, expected in cases:
            instances = initialized_instances(*models)
            self.assertEqual([loss_check_misses_solutions(inst) for inst in instances], expected, str(models))
            # and the loss of a solution is indeed positive for the detected instances (the clause's first solution has
            # only its last literal true), zero for the others
            for inst, flagged in zip(instances, expected):
                sol = self.assignments(None, inst, n_random=0)[0]
                hard = torch.zeros(1, inst.max_var_count, inst.merged_domain_size)
                hard[0, :inst.var_count] = one_hot(sol.to(hard.device), inst.merged_domain_min, inst.merged_domain_size)
                self.assertEqual(solved_instances(hard, [inst]).item(), not flagged, str(models))

    def test_per_instance_parallel_loss_sums_to_the_total(self):
        instances = initialized_instances(*self.batches()[0])
        n_max, D, A = instances[0].max_var_count, instances[0].merged_domain_size, 3
        preds = torch.softmax(torch.randn(len(instances), A, n_max, D, dtype=torch.float64), -1)
        cache = {}  # shared by the loss_dims: the index tensors do not depend on it
        for loss_dim in (0, 1, 2):
            packed = build_augmented_predictions_batched(preds, instances, loss_dim)
            per_instance = calculate_parallel_loss(packed, instances, loss_dim, per_instance=True)
            cached = build_augmented_predictions_batched(preds, instances, loss_dim, cache=cache)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(cached, packed)))
            self.assertTrue(torch.equal(calculate_parallel_loss(cached, instances, loss_dim, per_instance=True, cache=cache), per_instance))
            self.assertEqual(tuple(per_instance.shape), (A, len(instances)))
            self.assertAlmostEqual(per_instance.sum().item(), calculate_parallel_loss(packed, instances, loss_dim).item(), places=10)
            for i, inst in enumerate(instances):  # an instance alone gives its own column
                alone = calculate_parallel_loss(build_augmented_predictions_batched(preds[i:i + 1], [inst], loss_dim), [inst], loss_dim)
                self.assertAlmostEqual(per_instance[:, i].sum().item(), alone.item(), places=10)

    def test_solve_by_loss_gives_the_same_run_as_by_cpmpy(self):
        """Same seed, untrained model: the solved check by the loss stops at the same iteration with the same values. An
        instance whose solutions have a positive loss (alldifferent of 3 variables over 5 values) gets a warning and does not
        stop (the accepted risk of the flag, see LIMITATIONS.md), while cpmpy stops it at its first solution."""
        import contextlib, io
        from cpmpy.consformer.model.consformer import build_consformer
        hyperparams = {"rpe": "mask", "ape_dim": 1, "layer_count": 1}
        y = intvar(1, 5, shape=3, name="ad3")
        for flagged, make in ((False, TestParallelMatchesSequential.solvable_expression_model), (True, lambda: Model(AllDifferent(y)))):
            runs, out = {}, {}
            for by_loss in (False, True):
                log, out[by_loss] = {}, io.StringIO()
                torch.manual_seed(0)
                with patch("cpmpy.solvers.consformer.build_consformer", side_effect=lambda params, path: build_consformer(params)), \
                     patch("cpmpy.solvers.consformer.SOLVED_CHECK_BY_LOSS", by_loss), \
                     patch("cpmpy.solvers.consformer.BREAK_UPON_SOLVE", True), contextlib.redirect_stdout(out[by_loss]):
                    solver = CPM_consformer()
                    solved = solver.solve(model=make(), model_path="unused", max_iters=50, hyperparams=hyperparams, instance_log=log)
                runs[by_loss] = (solved, log["n_iters"], [int(v.value()) for v in solver.instances[-1].var_list])
            self.assertTrue(runs[False][0])  # solved, so the stop is covered
            self.assertEqual("WARNING" in out[True].getvalue(), flagged)
            self.assertNotIn("WARNING", out[False].getvalue())
            if flagged:
                self.assertLess(runs[False][1], 50)
                self.assertEqual(runs[True][1], 50)
            else:
                self.assertEqual(runs[True], runs[False])


class TestRandomAssignment(unittest.TestCase):
    """Initial assignment of the free variables (training and solving), see the hyperparameter hard_random_init."""

    @staticmethod
    def domain_mask():  # 64 variables over 6 values, variable i allowed in [i % 3, i % 3 + 2]
        mask = torch.full((64, 6), float("-inf"))
        for i in range(64):
            mask[i, i % 3:i % 3 + 3] = 0
        return mask

    def test_hard_init_is_one_hot_within_the_domain(self):
        mask = self.domain_mask()
        x = random_assignment(torch.zeros(64, 6), mask, hard_random_init=True)
        self.assertTrue(torch.all((x == 0) | (x == 1)))
        torch.testing.assert_close(x.sum(-1), torch.ones(64))
        self.assertTrue(torch.all(x[mask == float("-inf")] == 0))
        self.assertGreater(len(set(x.argmax(-1).tolist())), 1)  # random values, not a fixed one

    def test_soft_init_of_the_original_consformer(self):
        mask = self.domain_mask()
        x = random_assignment(torch.zeros(64, 6), mask, hard_random_init=False)
        torch.testing.assert_close(x.sum(-1), torch.ones(64))
        self.assertTrue(torch.all(x[mask == float("-inf")] == 0))
        self.assertTrue(torch.all(x[mask == 0] < 0.6))  # near-uniform over 3 values: at most e / (e + 2) ~ 0.58

    def test_hyperparameter(self):
        self.assertIs(get_hyperparameters(3, {})["hard_random_init"], False)
        self.assertIs(get_hyperparameters(3, {"hard_random_init": True})["hard_random_init"], True)


class TestLogLoss(unittest.TestCase):
    """Loss of the top-level binary constraints with the hyperparameter log_loss: -log P(holds) instead of 1 - P(holds)."""

    @staticmethod
    def models():  # a single constraint each: the loss of an instance is the loss of its constraint
        x = intvar(1, 3, shape=2, name="x")
        return [Model(x[0] != x[1]), Model(x[0] <= x[1]), Model(x[0] > x[1])]

    def test_log_of_the_probability_that_the_constraint_holds(self):
        instances = initialized_instances(*self.models())
        torch.manual_seed(0)
        predictions = torch.softmax(torch.randn(len(instances), 4, 2, 3), -1)  # 4 soft copies of each instance
        aug_preds = [augmented(p, instance) for p, instance in zip(predictions, instances)]
        for loss_dim in (0, 1, 2):
            violation = calculate_parallel_loss(aug_preds, instances, loss_dim, per_instance=True)  # 1 - P(holds)
            log_loss = calculate_parallel_loss(aug_preds, instances, loss_dim, per_instance=True, log_loss=True)
            sequential = sequential_reference_loss(aug_preds, instances, loss_dim, log_loss=True)
            # clamped: with loss_dim 0 / 1, a constraint can be surely violated (violation 1) even on soft predictions
            torch.testing.assert_close(log_loss, -torch.log((1 - violation).clamp_min(1e-6)))
            torch.testing.assert_close(sequential, log_loss.sum(), rtol=1e-5, atol=1e-6)

    def test_zero_on_solutions(self):
        instances = initialized_instances(*self.models())
        hard = one_hot(torch.tensor([[1, 2], [1, 2], [1, 2]]))  # x = (1, 2): x0 != x1 and x0 <= x1 hold, x0 > x1 does not
        aug_preds = [augmented(h.unsqueeze(0), instance) for h, instance in zip(hard, instances)]
        for loss_dim in (0, 1, 2):
            log_loss = calculate_parallel_loss(aug_preds, instances, loss_dim, per_instance=True, log_loss=True)[0]
            torch.testing.assert_close(log_loss, torch.stack([torch.tensor(0.0), torch.tensor(0.0), -torch.log(torch.tensor(1e-6))]))

    def test_hyperparameter(self):
        self.assertIs(get_hyperparameters(3, {})["log_loss"], False)
        self.assertIs(get_hyperparameters(3, {"log_loss": True})["log_loss"], True)


class TestBatchedSolve(unittest.TestCase):
    """CPM_consformer.solve_batch: batch_size instances per forward pass, solved instances leave the batch."""

    @staticmethod
    def models():  # different sizes, and domains (booleans: another network input size, so another sub-batch)
        return [graph_coloring_model(), inequalities_model(), TestParallelMatchesSequential.solvable_expression_model(),
                mixed_constraints_model(4, with_alldifferent=False), bool_negation_model(), mixed_constraints_model(5, with_alldifferent=False),
                global_cardinality_model()]

    def run_batch(self, models, batch_size, by_loss=False, max_iters=30):
        """Runs solve_batch with an untrained deterministic network: no random draws (Gumbel noise, subset improvement, initial
        assignment), which are made for the whole batch at once, so that the run of an instance does not depend on the other
        instances of its batch. Returns per model (solved, n_iters, values), the logs, and the batch size of every forward pass."""
        from cpmpy.consformer.model.consformer import build_consformer
        sizes = []

        def build(params, path):
            torch.manual_seed(0)  # same weights for every network
            network = build_consformer(params)
            forward = network.forward

            def recording_forward(x, *args, **kwargs):
                sizes.append(x.shape[0])
                return forward(x, *args, **kwargs)
            network.forward = recording_forward
            return network

        def initial_logits(t):  # (B, max_var_count, D): a fixed pattern per (variable, value), the same at every batch position
            rows, cols = (torch.arange(n, device=t.device) for n in t.shape[-2:])
            return ((rows[:, None] * 7 + cols[None, :] * 3) % 5 / 5.0).expand_as(t).clone()

        logs = [{} for _ in models]
        with patch("cpmpy.solvers.consformer.build_consformer", side_effect=build), patch("torch.rand_like", side_effect=initial_logits), \
             patch("cpmpy.solvers.consformer.SOLVED_CHECK_BY_LOSS", by_loss), patch("cpmpy.solvers.consformer.BREAK_UPON_SOLVE", True):
            hyperparams = {"rpe": "mask", "ape_dim": 1, "layer_count": 1, "no_gumbel": True, "subset_threshold": 0.0}
            solved = CPM_consformer().solve_batch(models, hyperparams=hyperparams,
                                                  model_path="unused", max_iters=max_iters, batch_size=batch_size, instance_logs=logs)
            runs = [(s, log["n_iters"], [int(v.value()) for v in sorted(get_variables(m.constraints), key=str)])
                    for s, log, m in zip(solved, logs, models)]
        return runs, logs, sizes

    def test_same_runs_whatever_the_batch_size_and_the_check(self):
        models = self.models()
        reference, _, sizes = self.run_batch(models, batch_size=1)
        self.assertEqual(max(sizes), 1)
        self.assertTrue(any(r[0] for r in reference) and any(r[1] > 1 for r in reference))  # some stop, after some iterations
        for batch_size, by_loss in ((len(models), False), (3, False), (len(models), True)):
            runs, _, sizes = self.run_batch(models, batch_size, by_loss)
            self.assertEqual(runs, reference, f"batch_size {batch_size}, by_loss {by_loss}")
            self.assertGreater(max(sizes), 1)

    def test_solved_instances_leave_the_batch(self):
        models = [graph_coloring_model(), inequalities_model(), global_cardinality_model()]  # same domains: a single batch
        runs, logs, sizes = self.run_batch(models, batch_size=len(models), max_iters=40)
        self.assertEqual(sizes[0], len(models))
        self.assertEqual(sizes, sorted(sizes, reverse=True))  # the batch only shrinks
        self.assertLess(sizes[-1], len(models))               # (some instance left it)
        self.assertEqual(len(sizes), max(r[1] for r in runs))
        self.assertEqual(sum(sizes), sum(r[1] for r in runs))  # one row per instance and iteration it is still iterating
        for log in logs:
            self.assertGreater(log["time_share"], 0)
            self.assertGreaterEqual(log["time_wall"], 0)
        self.assertLessEqual(sum(log["time_share"] for log in logs), max(log["time_wall"] for log in logs) + 1e-3)


class TestSolverTrainingBoundary(unittest.TestCase):
    """The solver assembles self-supervised training data before creating a Trainer."""

    def test_train_builds_masked_synthetic_batch_without_external_data(self):
        """Synthetic training data has the exact one-hot, graph, and padding tensor contracts."""
        model = all_different_model_with_constant()
        solver = CPM_consformer()
        hyperparams = {
            "batch_size": 1,
            "synthetic_dataset_size": 1,
            "train_proportion": 1.0,
            "val_proportion": 0.0,
            "quad_regularizer_coef": 0,
            "lin_regularizer_coef": 0,
            "loss_dim": 1,
        }
        logs = {
            "train_time_epoch": [],
            "train_loss": [],
            "train_constraint_accuracy": [],
            "val_time_epoch": [],
            "val_loss": [],
            "val_constraint_accuracy": [],
            "params": 0,
            "learnable_params": 0,
        }

        with tempfile.TemporaryDirectory() as output_dir, patch(
            "cpmpy.solvers.consformer.build_trainer"
        ) as build_trainer:
            build_trainer.return_value.train.return_value = logs
            solver.train([model], hyperparams=hyperparams, model_save_path=output_dir)

            train_loader = build_trainer.call_args.args[1]
            inputs, graphs, editable, padding, dom_mask, dom_feats = train_loader.dataset.dataset.tensors

        self.assertEqual(inputs.shape, (1, 3, 3))
        self.assertEqual(graphs.shape, (1, 3, 3))
        self.assertEqual(editable.shape, (1, 3))
        self.assertEqual(padding.shape, (1, 3))
        torch.testing.assert_close(inputs[0, 0], torch.tensor([0.0, 1.0, 0.0]), check_device=False)
        torch.testing.assert_close(inputs[0, 1:], torch.zeros(2, 3), check_device=False)
        self.assertFalse(editable[0, 0])
        self.assertTrue(editable[0, 1:].all())
        self.assertFalse(padding.any())

    def test_train_rejects_labels_or_masks_without_data(self):
        """Training must not accept metadata that cannot be aligned to an input batch."""
        solver = CPM_consformer()
        with self.assertRaisesRegex(Exception, "Data labels or variable masks"):
            solver.train([graph_coloring_model()], data_labels=torch.tensor([[1, 2, 3]]))


class TestExternalValidationSet(unittest.TestCase):
    """With train_proportion == 1.0, an external set (ex. the test set) given to training provides the
    validation set: its first int(val_proportion * size) instances, while the whole training set is trained on."""

    HYPERPARAMS = {
        "batch_size": 2,
        "synthetic_dataset_size": 4,
        "train_proportion": 1.0,
        "val_proportion": 0.5,
        "quad_regularizer_coef": 0,
        "lin_regularizer_coef": 0,
        "loss_dim": 1,
    }

    @staticmethod
    def _train(models, hyperparams, **kwargs):
        """Runs the dataset assembly of training, returns (train_loader, test_loader, build_trainer kwargs)."""
        with tempfile.TemporaryDirectory() as output_dir, patch(
            "cpmpy.solvers.consformer.build_trainer"
        ) as build_trainer:
            build_trainer.return_value.train.return_value = {}
            CPM_consformer().train(models, hyperparams=hyperparams, model_save_path=output_dir, **kwargs)
            call = build_trainer.call_args
        return call.args[1], call.args[2], call.kwargs

    def test_static_val_model_with_data_takes_first_proportion_of_external_data(self):
        """The validation set is the first half of the external data, the training set is the full training data."""
        train_data = torch.tensor([[2, 1, 3], [2, 3, 1]])
        val_data = torch.tensor([[2, 1, 3], [2, 3, 1], [2, 1, 1], [2, 3, 3]])
        val_mask = torch.tensor([[False, True, False]]).repeat(4, 1)
        val_data_before = val_data.clone()
        train_loader, test_loader, kwargs = self._train(
            [all_different_model_with_constant()], self.HYPERPARAMS,
            data=train_data, variable_mask=torch.ones_like(train_data, dtype=torch.bool),
            val_models=[all_different_model_with_constant()], val_data=val_data, val_variable_mask=val_mask,
        )

        self.assertEqual(len(train_loader.dataset), 2)
        self.assertEqual(len(test_loader.dataset), 2)
        self.assertEqual(len(kwargs["train_cpm_instances"]), 1)
        self.assertEqual(len(kwargs["test_cpm_instances"]), 1)
        self.assertIsNot(kwargs["train_cpm_instances"][0], kwargs["test_cpm_instances"][0])

        val_inputs, _, val_editable, val_padding, _, _ = test_loader.dataset.dataset.tensors
        # Instances 0 and 1 of the external set: x[1] editable (blank), x[0] == 2 and x[2] fixed by the data
        expected_inputs = torch.zeros(2, 3, 3)
        expected_inputs[:, 0, 1] = 1.0
        expected_inputs[0, 2, 2] = 1.0  # value 3
        expected_inputs[1, 2, 0] = 1.0  # value 1
        torch.testing.assert_close(val_inputs, expected_inputs, check_device=False)
        torch.testing.assert_close(val_editable, torch.tensor([[False, True, False]]).repeat(2, 1), check_device=False)
        self.assertFalse(val_padding.any())
        # The caller's tensor (ex. the test set, reused for evaluation) is left untouched
        torch.testing.assert_close(val_data, val_data_before)

    def test_dynamic_val_models_without_data_take_first_proportion_of_models(self):
        """With one model per external instance and no data, the first half of the models is kept."""
        val_models = [graph_coloring_model() for _ in range(4)]
        train_loader, test_loader, kwargs = self._train(
            [all_different_model()], self.HYPERPARAMS, val_models=val_models,
        )

        self.assertEqual(len(train_loader.dataset), self.HYPERPARAMS["synthetic_dataset_size"])
        self.assertEqual(len(test_loader.dataset), 2)
        self.assertEqual(len(kwargs["train_cpm_instances"]), 1)
        self.assertEqual(len(kwargs["test_cpm_instances"]), 2)
        val_inputs, val_graphs, val_editable, _, _, _ = test_loader.dataset.dataset.tensors
        # Path graph 0-1-2 of the graph coloring models, every variable editable
        torch.testing.assert_close(val_graphs, torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]]).repeat(2, 1, 1), check_device=False)
        self.assertTrue(val_editable.all())
        self.assertFalse(val_inputs.any())

    def test_zero_val_proportion_gives_empty_validation_set(self):
        """val_proportion == 0 with an external set trains without validation."""
        train_loader, test_loader, kwargs = self._train(
            [all_different_model()], self.HYPERPARAMS | {"val_proportion": 0.0},
            val_models=[graph_coloring_model() for _ in range(4)],
        )
        self.assertEqual(len(train_loader.dataset), self.HYPERPARAMS["synthetic_dataset_size"])
        self.assertEqual(len(test_loader.dataset), 0)

    def test_external_val_set_rejected_when_train_proportion_below_one(self):
        """An external validation set is ambiguous when part of the training set is already held out."""
        with self.assertRaisesRegex(Exception, "train_proportion"):
            self._train([all_different_model()], self.HYPERPARAMS | {"train_proportion": 0.8},
                        val_models=[all_different_model()])

    def test_external_val_set_without_labels_rejected_when_training_has_labels(self):
        """The trainer uses a single has_labels flag, so a labelled training set needs a labelled validation set."""
        train_data = torch.tensor([[2, 1, 3], [2, 3, 1]])
        with self.assertRaisesRegex(Exception, "external validation set has none"):
            self._train(
                [all_different_model_with_constant()], self.HYPERPARAMS,
                data=train_data, variable_mask=torch.ones_like(train_data, dtype=torch.bool), data_labels=train_data,
                val_models=[all_different_model_with_constant()], val_data=train_data,
                val_variable_mask=torch.ones_like(train_data, dtype=torch.bool),
            )


SKIP_LIMITATIONS_FLAG = "--skip-limitations"
SKIP_LIMITATIONS = False  # set by the command line flag above, read by load_tests


def _test_modules(package):
    """The test*.py modules of a package (not of its subpackages), sorted by name."""
    for module_info in sorted(pkgutil.iter_modules(package.__path__), key=lambda m: m.name):
        if not module_info.ispkg and module_info.name.startswith("test"):
            yield importlib.import_module(f"{package.__name__}.{module_info.name}")


def load_tests(loader, standard_tests, pattern):
    """unittest hook, called both by unittest.main() and by python -m unittest: adds the tests of every test*.py module of
    the tests/ folder and, unless SKIP_LIMITATIONS, of tests/limitations, to the tests of this file, so that running this
    file runs the whole suite."""
    from cpmpy.consformer import tests
    from cpmpy.consformer.tests import limitations
    modules = list(_test_modules(tests))
    if SKIP_LIMITATIONS:
        print(f"{SKIP_LIMITATIONS_FLAG}: not running the tests of known limitations ({limitations.__name__})", file=sys.stderr)
    else:
        modules += _test_modules(limitations)
    for module in modules:
        standard_tests.addTests(loader.loadTestsFromModule(module))
    return standard_tests


if __name__ == "__main__":
    if SKIP_LIMITATIONS_FLAG in sys.argv:  # removed before unittest parses the command line, which would reject it
        sys.argv.remove(SKIP_LIMITATIONS_FLAG)
        SKIP_LIMITATIONS = True
    unittest.main()


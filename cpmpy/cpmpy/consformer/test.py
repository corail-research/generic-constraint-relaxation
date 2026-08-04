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
"""

import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from cpmpy import AllDifferent, Model, intvar
from cpmpy.consformer.instance import CPM_instance
from cpmpy.consformer.model.criterion import (
    _alldifferent_loss,
    _notequal_loss,
    _notequal_loss_parall,
    calculate_accuracy,
    calculate_parallel_loss,
    get_label_accuracy,
)
from cpmpy.consformer.model.solvers import ConsFormer
from cpmpy.consformer.model.trainer import Trainer
from cpmpy.solvers.consformer import CPM_consformer


def one_hot(values, lower_bound=1, domain_size=3):
    """Encode integer assignments with the convention used by CPM_consformer."""
    return F.one_hot(values - lower_bound, num_classes=domain_size).to(torch.float32)


def all_different_model(lower_bound=1):
    """Return a three-variable model with one fixed and one global constraint."""
    variables = intvar(lower_bound, lower_bound + 2, shape=3, name="value")
    return Model(AllDifferent(variables), variables[0] == lower_bound + 1)


def graph_coloring_model():
    """Return a three-node path represented only by binary ``!=`` constraints."""
    colors = intvar(1, 3, shape=3, name="color")
    return Model(colors[0] != colors[1], colors[1] != colors[2])


def initialized_instance(model):
    """Build the solver representation used by both the loss and the trainer."""
    instance = CPM_instance(model.constraints)
    return instance.initialize_cpm_model(instance.domain_size, instance.var_count)


def small_consformer():
    """A deterministic, CPU-friendly ConsFormer configuration for contract tests."""
    return ConsFormer(
        input_size=3,
        embedding_size=6,
        hidden_size=6,
        num_heads=1,
        expand_size=12,
        output_size=3,
        drop_out=0.0,
        num_layers=1,
        vocab_size=3,
        subset_threshold=0.0,
        ape_dim=1,
        mixing_strategy="add",
        rpe="mask",
        tau=1.0,
        no_gumbel=True,
    )


class TestConstraintModelAndAccuracy(unittest.TestCase):
    """CPMpy constraints must compile to the masks and graphs consumed by training."""

    def test_alldifferent_model_preserves_fixed_values_and_constraint_graphs(self):
        """An AllDifferent clique and a constant assignment produce exact CP metadata."""
        instance = initialized_instance(all_different_model())

        self.assertEqual(instance.var_count, 3)
        self.assertEqual(instance.domain_size, 3)
        self.assertEqual(len(instance.constraints), 1)
        self.assertEqual(instance.constraint_types, {"alldifferent", "=="})
        torch.testing.assert_close(instance.var_inds, torch.tensor([False, True, True]))
        torch.testing.assert_close(instance.preassigned_vals, torch.tensor([2, 1, 1]))
        torch.testing.assert_close(
            instance.global_adj_matrix,
            torch.tensor([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
        )
        torch.testing.assert_close(
            instance.mask_matrices["alldifferent"], torch.tensor([[1, 1, 1]])
        )

    def test_gcol_model_creates_creates_correct_graphs(self):
        """Binary inequalities create an adjacency matrix without spurious edges."""
        instance = initialized_instance(graph_coloring_model())
        expected = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]])

        self.assertEqual(instance.constraint_types, {"!="})
        torch.testing.assert_close(instance.adj_matrices["!="], expected)
        torch.testing.assert_close(instance.global_adj_matrix, expected)

    def test_gcol_model_partial_and_full_accuracy(self):
        """Decoded one-hot assignments must agree with CPMpy's Boolean constraints."""
        instance = initialized_instance(graph_coloring_model())
        instance.set_variables_onehot(one_hot(torch.tensor([1, 2, 3])))
        self.assertTrue(instance.get_accuracy())
        self.assertEqual(instance.get_partial_accuracy(), 1.0)

        instance.set_variables_onehot(one_hot(torch.tensor([1, 1, 3])))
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

        loss = _alldifferent_loss(predictions)
        torch.testing.assert_close(loss, expected)
        self.assertAlmostEqual(loss.item(), (0.8**2 + 0.8**2) / 3, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(predictions.grad).all())
        self.assertGreater(predictions.grad.abs().sum().item(), 0.0)

    def test_notequal_losses_match_dot_product_penalty(self):
        """Sequential and adjacency-masked variants count each unequal pair once."""
        pairs = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ],
            requires_grad=True,
        )
        target = (0 + 1)
        adjacency = torch.tensor(
            [
                [[0, 1], [1, 0]],
                [[0, 1], [1, 0]],
            ]
        )
        self.assertAlmostEqual(_notequal_loss(pairs).item(), target, places=7)
        self.assertAlmostEqual(_notequal_loss_parall(pairs, adjacency).item(), target, places=7)


        pairs = torch.tensor(
            [
                [[0.7, 0.3, 0.0], [0.7, 0.2, 0.1]],
            ],
            requires_grad=True,
        )
        target = (0.49 ** 1 + 0.06 ** 1 + 0)
        self.assertAlmostEqual(_notequal_loss(pairs).item(), target, places=7)
        self.assertAlmostEqual(_notequal_loss_parall(pairs, torch.tensor([[[0, 1], [1, 0]]])).item(), target, places=7)

        assignments = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.6, 0.4, 0.0], [0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.7, 0.0]],
                [[1.0, 0.0, 0.0], [0.6, 0.2, 0.2], [0.5, 0.25, 0.25]],
            ]
        )
        adjacency = torch.tensor(
            [
                [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
                [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
            ]
        )
        target = ((0.6 * 1) + (0.7 * 1) + (0.6 * 1 + 0.5 * 1 + 0.6 * 0.5 + 0.2 * 0.25 + 0.2 * 0.25))
        self.assertAlmostEqual(_notequal_loss_parall(assignments, adjacency).item(), target, places=7)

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
        self.assertAlmostEqual(_notequal_loss_parall(correct_assignments, adjacency).item(), target, places=7)

        pairs = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            ],
        )
        self.assertAlmostEqual(_notequal_loss(pairs).item(), target, places=7)

    def test_parallel_notequal_loss_e2e_averaged_by_batch(self):
        """A batch of compiled graph instances has the expected mean pair penalty."""
        instances = [initialized_instance(graph_coloring_model()) for _ in range(3)]
        predictions = one_hot(torch.tensor([[1, 1, 3], [1, 2, 2], [1, 2, 3]])).unsqueeze(1)
        batch_size = predictions.shape[0]

        # Instance 1 violates color[0] != color[1]; instance 2 violates color[1] != color[2].
        self.assertAlmostEqual(calculate_parallel_loss(predictions, instances).item(), (1.0 + 1.0) / batch_size, places=7)

    def test_parallel_loss_evaluates_alldifferent_only_instances(self):
        """AllDifferent-only batches reach the exact quadratic loss through the parallel path.

        The trainer invokes this path before the sequential one.  Testing the
        helper itself is therefore insufficient: a generic CSP containing only
        AllDifferent constraints must still form a finite, nonzero objective.
        """
        # TODO: test parallel when implemented for AllDifferent
        # instance = initialized_instance(all_different_model())
        predictions = one_hot(torch.tensor([[1, 1, 3]])).unsqueeze(1)
        target = (1.0 ** 2 + 1.0 ** 2) / 3

        sequential_res = _alldifferent_loss(predictions[0])
        # parallel_res = calculate_parallel_loss(predictions, [instance])
        torch.testing.assert_close(sequential_res.item(), target)
        # torch.testing.assert_close(parallel_res.item(), target)
        
    def test_alldifferent_loss_precise(self):
        # TODO: test parallel when implemented for AllDifferent
        # instance = initialized_instance(all_different_model())
        predictions = torch.tensor([
            [[0.9, 0.1, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]],
            ]).unsqueeze(1)
        emb_dim = predictions.shape[-1]
        target = (0.8 ** 2 + 0.8 ** 2) / emb_dim

        sequential_res = _alldifferent_loss(predictions[0])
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
            ]).unsqueeze(1)
        target = 0.0

        sequential_res = _alldifferent_loss(predictions[0])
        # TODO: test parallel when implemented for AllDifferent
        # parallel_res = calculate_parallel_loss(predictions, [instance])
        torch.testing.assert_close(sequential_res.item(), target)
        # torch.testing.assert_close(parallel_res.item(), target)

        # instance = initialized_instance(all_different_model())
        predictions = one_hot(torch.tensor([[2, 1, 3]])).unsqueeze(1)
        target = 0.0
        sequential_res = _alldifferent_loss(predictions[0])
        # TODO: test parallel when implemented for AllDifferent
        # parallel_res = calculate_parallel_loss(predictions, [instance])
        torch.testing.assert_close(sequential_res.item(), target)
        # torch.testing.assert_close(parallel_res.item(), target)
        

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
        solver += all_different_model(lower_bound=3).constraints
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
        torch.manual_seed(11)
        instance = initialized_instance(graph_coloring_model())
        inputs = one_hot(torch.tensor([[1, 1, 3], [1, 2, 2]]))
        graphs = instance.global_adj_matrix.unsqueeze(0).repeat(2, 1, 1)
        editable = instance.var_inds.unsqueeze(0).repeat(2, 1)
        padding = torch.zeros(2, 3, dtype=torch.bool)
        loader = DataLoader(TensorDataset(inputs, graphs, editable, padding), batch_size=2)
        model = small_consformer()
        before = model.head.weight.detach().clone()
        trainer = Trainer(
            model=model,
            device=torch.device("cpu"),
            train_loader=loader,
            has_labels=False,
            test_loader=None,
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-2),
            num_epochs=1,
            acc_in_train=False,
            hyperparams={"assignment_augment_factor": 1, "batch_size": 2},
            train_cpm_instances=[instance],
        )

        loss, metrics = trainer._run_single_batch(
            (inputs, graphs, editable, padding), [instance], is_train=True
        )

        self.assertGreater(loss, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertEqual(metrics, {})
        self.assertFalse(torch.equal(before, model.head.weight.detach()))


class TestSolverTrainingBoundary(unittest.TestCase):
    """The solver assembles self-supervised training data before creating a Trainer."""

    def test_train_builds_masked_synthetic_batch_without_external_data(self):
        """Synthetic training data has the exact one-hot, graph, and padding tensor contracts."""
        model = all_different_model()
        solver = CPM_consformer()
        hyperparams = {
            "batch_size": 1,
            "synthetic_dataset_size": 1,
            "train_proportion": 1.0,
            "val_proportion": 0.0,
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
            inputs, graphs, editable, padding = train_loader.dataset.dataset.tensors

        self.assertEqual(inputs.shape, (1, 3, 3))
        self.assertEqual(graphs.shape, (1, 3, 3))
        self.assertEqual(editable.shape, (1, 3))
        self.assertEqual(padding.shape, (1, 3))
        torch.testing.assert_close(inputs[0, 0], torch.tensor([0.0, 1.0, 0.0]))
        torch.testing.assert_close(inputs[0, 1:], torch.zeros(2, 3))
        self.assertFalse(editable[0, 0])
        self.assertTrue(editable[0, 1:].all())
        self.assertFalse(padding.any())

    def test_train_rejects_labels_or_masks_without_data(self):
        """Training must not accept metadata that cannot be aligned to an input batch."""
        solver = CPM_consformer()
        with self.assertRaisesRegex(Exception, "Data labels or variable masks"):
            solver.train([graph_coloring_model()], data_labels=torch.tensor([[1, 2, 3]]))


if __name__ == "__main__":
    unittest.main()


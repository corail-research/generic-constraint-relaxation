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

from cpmpy import AllDifferent, GlobalCardinalityCount, Model, intvar
from cpmpy.consformer.instance import CPM_instance
from cpmpy.consformer.model.criterion import (
    _alldifferent_loss,
    _notequal_loss,
    _notequal_loss_parall,
    _inequality_loss,
    _cardinality_loss,
    get_inequality_loss_mask,
    calculate_accuracy,
    calculate_parallel_loss,
    calculate_sequential_loss,
    get_label_accuracy,
    PARALLELIZABLE_CONSTRAINTS_ADJ,
)
from cpmpy.consformer.model.solvers import ConsFormer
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


def initialized_instance(model):
    """Build the solver representation used by both the loss and the trainer."""
    instance = CPM_instance(model.constraints)
    return instance.initialize_cpm_model(instance.domain_lb, instance.domain_size, instance.var_count)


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
        self.assertEqual(
            solver.instances[0].adj_matrices["alldifferent"].shape, graphs.shape[1:]
        )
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
        self.assertEqual(
            solver.instances[0].adj_matrices["alldifferent"].shape, graphs.shape[1:]
        )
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
        # constraint-specific adjacency matrix is not symmetric like global one,
        # to avoid computing the loss twice
        expected = torch.tensor([[0, 1, 0], [0, 0, 1], [0, 0, 0]]) 
        expected_global = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]])

        self.assertEqual(instance.constraint_types, {"!="})
        torch.testing.assert_close(instance.adj_matrices["!="], expected)
        torch.testing.assert_close(instance.global_adj_matrix, expected_global)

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
        expected_1 = torch.tensor([[0, 1, 0], [0, 0, 0], [0, 0, 0]])
        expected_2 = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 0, 0]])
        expected_global = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) # Global is symmetrical

        self.assertEqual(instance.constraint_types, {"<=", ">"})
        torch.testing.assert_close(instance.adj_matrices["<="], expected_1)
        torch.testing.assert_close(instance.adj_matrices[">"], expected_2)
        torch.testing.assert_close(instance.global_adj_matrix, expected_global)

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
                [[0, 1], [0, 0]],
                [[0, 1], [0, 0]],
            ]
        )
        self.assertAlmostEqual(_notequal_loss(pairs, loss_dim=1).item(), target, places=7)
        self.assertAlmostEqual(_notequal_loss_parall(pairs, adjacency, loss_dim=1).item(), target, places=7)

        self.assertAlmostEqual(_notequal_loss(pairs, loss_dim=2).item(), target, places=7)
        self.assertAlmostEqual(_notequal_loss_parall(pairs, adjacency, loss_dim=2).item(), target, places=7)


        pairs = torch.tensor(
            [
                [[0.7, 0.3, 0.0], [0.7, 0.2, 0.1]],
            ],
            requires_grad=True,
        )
        target = (0.49 ** 1 + 0.06 ** 1 + 0)
        target_dim1 = (0.7+0.7-1) + 0 + 0
        self.assertAlmostEqual(_notequal_loss(pairs, loss_dim=1).item(), target_dim1, places=7)
        self.assertAlmostEqual(_notequal_loss_parall(pairs, torch.tensor([[[0, 1], [0, 0]]]), loss_dim=1).item(), target_dim1, places=7)

        self.assertAlmostEqual(_notequal_loss(pairs, loss_dim=2).item(), target, places=7)
        self.assertAlmostEqual(_notequal_loss_parall(pairs, torch.tensor([[[0, 1], [0, 0]]]), loss_dim=2).item(), target, places=7)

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
        self.assertAlmostEqual(_notequal_loss_parall(assignments, adjacency, loss_dim=1).item(), target_dim1, places=6)
        self.assertAlmostEqual(_notequal_loss_parall(assignments, adjacency, loss_dim=2).item(), target, places=6)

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
        self.assertAlmostEqual(_notequal_loss_parall(correct_assignments, adjacency, loss_dim=1).item(), target, places=7)
        self.assertAlmostEqual(_notequal_loss_parall(correct_assignments, adjacency, loss_dim=2).item(), target, places=7)

        pairs = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            ],
        )
        self.assertAlmostEqual(_notequal_loss(pairs, loss_dim=1).item(), target, places=7)
        self.assertAlmostEqual(_notequal_loss(pairs, loss_dim=2).item(), target, places=7)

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
        """Sequential and adjacency-masked variants count each unequal pair once."""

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
        ineq_mask = get_inequality_loss_mask(">=", 3, assignments.device)
        target = 1 + 1 + 1 + 0
        self.assertAlmostEqual(_inequality_loss(assignments, ineq_mask).item(), target, places=7)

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
        ineq_mask = get_inequality_loss_mask(">", 3, assignments.device)
        target = (0.5 * 1) + (0.3 + 0.3*0.9 + 0.4*0.4) + (0.4 + 0.2*0.5 + 0.4*0.3) + (1-0.25)
        self.assertAlmostEqual(_inequality_loss(assignments, ineq_mask).item(), target, places=6)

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
        ineq_mask = get_inequality_loss_mask("<", 4, assignments.device)
        target = 1 + 0.05 + (0.2 + 0.9*0.3 + 0.3*0.5) + 0.0625*10
        self.assertAlmostEqual(_inequality_loss(assignments, ineq_mask).item(), target, places=6)


    def test_inequalities_losses_when_correct(self):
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
        ineq_mask = get_inequality_loss_mask("<=", 3, correct_assignments.device)
        self.assertAlmostEqual(_inequality_loss(correct_assignments, ineq_mask).item(), target, places=7)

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
        ineq_mask = get_inequality_loss_mask(">", 4, correct_assignments.device)
        self.assertAlmostEqual(_inequality_loss(correct_assignments, ineq_mask).item(), target, places=7)

    def test_parallel_notequal_loss_e2e_by_batch(self):
        instances = [initialized_instance(graph_coloring_model()) for _ in range(3)]
        predictions = one_hot(torch.tensor([[1, 1, 3], [1, 2, 2], [1, 2, 3]]))

        # Instance 1 violates color[0] != color[1]; instance 2 violates color[1] != color[2].
        PARALLELIZABLE_CONSTRAINTS_ADJ.remove("!=")
        self.assertAlmostEqual(calculate_sequential_loss(predictions, instances[0], loss_dim=1).item(), (1.0 + 1.0), places=7)
        self.assertAlmostEqual(calculate_sequential_loss(predictions, instances[0], loss_dim=2).item(), (1.0 + 1.0), places=7)
        PARALLELIZABLE_CONSTRAINTS_ADJ.add("!=")
        self.assertAlmostEqual(calculate_parallel_loss(predictions.unsqueeze(1), instances, loss_dim=1).item(), (1.0 + 1.0), places=7)
        self.assertAlmostEqual(calculate_parallel_loss(predictions.unsqueeze(1), instances, loss_dim=2).item(), (1.0 + 1.0), places=7)
    
    def test_parallel_inequalities_loss_e2e_by_batch(self):
        instances = [initialized_instance(inequalities_model()) for _ in range(3)]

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
        
        for pred, targ in zip(predictions, targets):
            PARALLELIZABLE_CONSTRAINTS_ADJ.add("<=")
            PARALLELIZABLE_CONSTRAINTS_ADJ.add(">")
            self.assertAlmostEqual(calculate_parallel_loss(pred.unsqueeze(1), instances, loss_dim=1).item(), targ, places=6)
            PARALLELIZABLE_CONSTRAINTS_ADJ.remove("<=")
            PARALLELIZABLE_CONSTRAINTS_ADJ.remove(">")
            self.assertAlmostEqual(calculate_sequential_loss(pred, instances[0], loss_dim=1).item(), targ, places=6)

    def test_sequential_loss_evaluates_alldifferent_from_instances(self):
        instance = initialized_instance(all_different_model_with_constant())

        predictions = one_hot(torch.tensor([[1, 1, 3]]))
        target = (1.0 ** 2 + 1.0 ** 2) / 3
        sequential_res = calculate_sequential_loss(predictions, instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), target)

        predictions = one_hot(torch.tensor([[2, 1, 3]]))
        target = 0.0
        sequential_res = calculate_sequential_loss(predictions, instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), target)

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
        
    def test_global_cardinality_count_loss(self):
        """GCC loss is mean((expected count per value - target count)^2)."""
        instance = initialized_instance(global_cardinality_model(counts=(1, 1, 1)))
        predictions = one_hot(torch.tensor([[1, 1, 3]]))

        expected = (1.0 + 1.0 + 0.0)
        sequential_res = calculate_sequential_loss(predictions, instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), expected)

        instance = initialized_instance(global_cardinality_model(counts=(2, 1, 0)))
        predictions = one_hot(torch.tensor([[1, 1, 3], [2, 1, 3]]))

        expected = ((0.0 + 1.0 + 1.0) + (1.0 + 0.0 + 1.0))
        sequential_res = calculate_sequential_loss(predictions, instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), expected)

        instance = initialized_instance(global_cardinality_model(counts=(0, 3, 0)))
        predictions = one_hot(torch.tensor([[2, 1, 3]]))

        expected = (1.0 + 2.0 + 1.0)
        sequential_res = calculate_sequential_loss(predictions, instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), expected)

    def test_global_cardinality_count_loss_when_correct(self):
        """GCC loss is zero when the assignment matches all target counts."""
        target = 0.0

        instance = initialized_instance(global_cardinality_model(counts=(1, 1, 1)))
        predictions = one_hot(torch.tensor([[2, 1, 3]]))
        sequential_res = calculate_sequential_loss(predictions, instance, loss_dim=1)
        torch.testing.assert_close(sequential_res.item(), target)

        instance = initialized_instance(global_cardinality_model(counts=(2, 1, 0)))
        predictions = one_hot(torch.tensor([[2, 1, 1]]))
        sequential_res = calculate_sequential_loss(predictions, instance, loss_dim=1)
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
        sequential_res = calculate_sequential_loss(predictions, instance, loss_dim=1)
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
        instance = CPM_instance(model.constraints).initialize_cpm_model(
            merged_domain_min=1, merged_domain_size=5, max_var_count=3
        )

        self.assertEqual([(var.lb, var.ub) for var in instance.var_list], [(1, 2), (2, 4), (3, 5)])
        self.assertEqual((instance.domain_lbs_list), [1, 2, 3])
        self.assertEqual((instance.domain_ubs_list), [2, 4, 5])
        self.assertEqual(instance.merged_domain_min, 1)
        self.assertEqual(instance.merged_domain_size, 5)
        self.assertEqual(instance.preassigned_vals.tolist(), [1, 2, 3])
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
        instance = CPM_instance(model.constraints).initialize_cpm_model(
            merged_domain_min=1, merged_domain_size=5, max_var_count=3
        )
        batch_size = 3
        domain_mask = self._expected_domain_mask().unsqueeze(0).repeat(batch_size, 1, 1)
        dom_feats = self._expected_domain_features().unsqueeze(0).repeat(batch_size, 1, 1)
        inputs = torch.zeros(batch_size, 3, 5)
        graphs = instance.global_adj_matrix.unsqueeze(0).repeat(batch_size, 1, 1)
        editable = instance.var_inds.unsqueeze(0).repeat(batch_size, 1)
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
        torch.manual_seed(11)
        instance = initialized_instance(graph_coloring_model())
        inputs = one_hot(torch.tensor([[1, 1, 3], [1, 2, 2]]))
        inputs_alt = one_hot(torch.tensor([[1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2], [1, 1, 3], [1, 2, 2]]))
        graphs = instance.global_adj_matrix.unsqueeze(0).repeat(2, 1, 1)
        graphs_alt = instance.global_adj_matrix.unsqueeze(0).repeat(12, 1, 1)
        editable = instance.var_inds.unsqueeze(0).repeat(2, 1)
        editable_alt = instance.var_inds.unsqueeze(0).repeat(12, 1)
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
            hyperparams={"assignment_augment_factor": 1, "batch_size": 2, "domain_encoding": "no", "quad_regularizer_coef": 0, "lin_regularizer_coef": 0, "loss_dim": 1},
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
            hyperparams={"assignment_augment_factor": 8, "batch_size": 10, "domain_encoding": "no", "quad_regularizer_coef": 0, "lin_regularizer_coef": 0, "loss_dim": 1},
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


if __name__ == "__main__":
    unittest.main()


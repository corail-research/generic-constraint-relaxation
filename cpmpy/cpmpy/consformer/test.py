#!/usr/bin/env python
from cpmpy.consformer.model.criterion import CustomGenericLoss
from cpmpy.transformations.get_variables import get_variables

from .sudoku import *
from ..consformer.model.consformer import build_consformer, get_hyperparameters

import unittest



"""
TODO: Tests to implement

- mock model to test generic logic
- loss functions: test loss value with mocked model (0 when perfect sudoku given, X when all same, and smthng in between when pseudo-rando)
- accuracy: test that actually counts number of solved all diffs in batch, and if give it fully solved sudokus check that instace_accuracy is actually the % of fully-solved problems

...

"""

class TestSudokuModel(unittest.TestCase):
    def setUp(self):
        self.model_3x3 = build_sudoku_N(3)
        # self.loss = CustomGenericLoss(self.model.constraints)
        self.solver_3x3 = CPM_consformer(self.model_3x3)
        
        self.model_4x4 = build_sudoku_N(4)
        # self.loss = CustomGenericLoss(self.model.constraints)
        self.solver_4x4 = CPM_consformer(self.model_4x4)

    def test_sudoku_3x3_is_built_correctly(self):
        self.assertIsNotNone(self.model_3x3)
        self.assertEqual(len(self.solver_3x3.constraints), 27)
        self.assertEqual(len(get_variables(self.solver_3x3.constraints)), 81)

    def test_sudoku_3x3_accuracy_partially_correct(self):
        x = torch.tensor([[
            1, 2, 3, 4, 6, 6, 7, 6, 1,
            1, 2, 3, 4, 6, 6, 8, 5, 2,
            1, 2, 3, 4, 6, 6, 9, 4, 3,
            1, 2, 3, 4, 5, 6, 7, 8, 9,
            1, 2, 3, 4, 5, 6, 7, 8, 9,
            1, 2, 3, 4, 5, 6, 7, 8, 9,
            1, 2, 3, 4, 5, 6, 7, 8, 9,
            1, 2, 3, 4, 5, 6, 7, 8, 9,
            1, 2, 3, 4, 5, 6, 7, 8, 8,
        ]])
        onehot = self.solver_3x3.list_to_onehot(x)

        self.solver_3x3.set_variables_onehot(onehot)
        acc = self.solver_3x3.get_accuracy()
        self.assertFalse(acc)

        partial_acc = self.solver_3x3.get_partial_accuracy()
        self.assertAlmostEqual(partial_acc, 6/27, places=4)

    def test_sudoku_3x3_accuracy_totally_incorrect(self):
        x = torch.tensor([[
            1, 2, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1,
        ]])
        onehot = self.solver_3x3.list_to_onehot(x)

        self.solver_3x3.set_variables_onehot(onehot)
        acc = self.solver_3x3.get_accuracy()
        self.assertFalse(acc)

        partial_acc = self.solver_3x3.get_partial_accuracy()
        self.assertEqual(partial_acc, 0)


    def test_sudoku_3x3_accuracy_correct(self):
        x = torch.tensor([[
            4, 3, 5, 2, 6, 9, 7, 8, 1,
            6, 8, 2, 5, 7, 1, 4, 9, 3,
            1, 9, 7, 8, 3, 4, 5, 6, 2,
            8, 2, 6, 1, 9, 5, 3, 4, 7,
            3, 7, 4, 6, 8, 2, 9, 1, 5,
            9, 5, 1, 7, 4, 3, 6, 2, 8,
            5, 1, 9, 3, 2, 6, 8, 7, 4,
            2, 4, 8, 9, 5, 7, 1, 3, 6,
            7, 6, 3, 4, 1, 8, 2, 5, 9,
        ]])
        onehot = self.solver_3x3.list_to_onehot(x)

        self.solver_3x3.set_variables_onehot(onehot)
        acc = self.solver_3x3.get_accuracy()
        self.assertTrue(acc)

        partial_acc = self.solver_3x3.get_partial_accuracy()
        self.assertEqual(partial_acc, 1)

    def test_sudoku_4x4_is_built_correctly(self):
        self.assertIsNotNone(self.model_4x4)
        self.assertEqual(len(self.solver_4x4.constraints), 16*3)
        self.assertEqual(len(get_variables(self.solver_4x4.constraints)), 16*16)

    def test_sudoku_4x4_accuracy_partially_correct(self):
        x = torch.tensor([
            [
            # Ruined the 1st element (11 --> 9)
            9, 9, 7, 8, 1, 5, 14, 4, 3, 2, 6, 10, 13, 15, 12, 16,
            16, 14, 4, 1, 3, 7, 13, 6, 8, 12, 9, 15, 10, 11, 5, 2,
            10, 13, 15, 6, 12, 2, 8, 11, 16, 5, 1, 4, 3, 7, 9, 14,
            3, 12, 5, 2, 10, 16, 9, 15, 13, 7, 14, 11, 1, 4, 6, 8,
            12, 4, 6, 10, 11, 8, 2, 1, 5, 14, 16, 7, 9, 3, 15, 13,
            8, 2, 14, 3, 7, 12, 16, 10, 6, 9, 15, 13, 11, 5, 1, 4,
            9, 15, 16, 7, 4, 14, 5, 13, 12, 3, 11, 1, 2, 10, 8, 6,
            5, 1, 11, 13, 6, 15, 3, 9, 2, 4, 10, 8, 12, 14, 16, 7,
            14, 8, 9, 15, 2, 1, 4, 7, 11, 10, 12, 3, 6, 16, 13, 5,
            4, 7, 13, 11, 5, 3, 6, 12, 1, 8, 2, 16, 15, 9, 14, 10,
            2, 3, 10, 16, 9, 13, 15, 14, 4, 6, 7, 5, 8, 1, 11, 12,
            6, 5, 1, 12, 8, 10, 11, 16, 9, 15, 13, 14, 7, 2, 4, 3,
            7, 10, 8, 9, 13, 11, 1, 2, 14, 16, 5, 12, 4, 6, 3, 15,
            13, 11, 12, 14, 15, 4, 7, 5, 10, 1, 3, 6, 16, 8, 2, 9,
            1, 16, 2, 4, 14, 6, 10, 3, 15, 13, 8, 9, 5, 12, 7, 11,
            15, 6, 3, 5, 16, 9, 12, 8, 7, 11, 4, 2, 14, 13, 10, 10
                                    # Ruined last element (1 --> 10)
            ],
            # 6 constraints broken, over the total of 16*3 = 48
        ])
        onehot = self.solver_4x4.list_to_onehot(x)

        self.solver_4x4.set_variables_onehot(onehot)
        acc = self.solver_4x4.get_accuracy()
        self.assertFalse(acc)

        partial_acc = self.solver_4x4.get_partial_accuracy()
        self.assertAlmostEqual(partial_acc, 42/48, places=4)

    def test_sudoku_4x4_accuracy_totally_incorrect(self):
        x = torch.tensor([[
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
            1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1,
        ]])
        onehot = self.solver_4x4.list_to_onehot(x)

        self.solver_4x4.set_variables_onehot(onehot)
        acc = self.solver_4x4.get_accuracy()
        self.assertFalse(acc)

        partial_acc = self.solver_4x4.get_partial_accuracy()
        self.assertEqual(partial_acc, 0)


    def test_sudoku_4x4_accuracy_correct(self):
        x = torch.tensor([
            [11, 9, 7, 8, 1, 5, 14, 4, 3, 2, 6, 10, 13, 15, 12, 16,
            16, 14, 4, 1, 3, 7, 13, 6, 8, 12, 9, 15, 10, 11, 5, 2,
            10, 13, 15, 6, 12, 2, 8, 11, 16, 5, 1, 4, 3, 7, 9, 14, 3,
            12, 5, 2, 10, 16, 9, 15, 13, 7, 14, 11, 1, 4, 6, 8, 12, 4,
            6, 10, 11, 8, 2, 1, 5, 14, 16, 7, 9, 3, 15, 13, 8, 2, 14,
            3, 7, 12, 16, 10, 6, 9, 15, 13, 11, 5, 1, 4, 9, 15, 16, 7,
            4, 14, 5, 13, 12, 3, 11, 1, 2, 10, 8, 6, 5, 1, 11, 13, 6,
            15, 3, 9, 2, 4, 10, 8, 12, 14, 16, 7, 14, 8, 9, 15, 2, 1,
            4, 7, 11, 10, 12, 3, 6, 16, 13, 5, 4, 7, 13, 11, 5, 3, 6,
            12, 1, 8, 2, 16, 15, 9, 14, 10, 2, 3, 10, 16, 9, 13, 15,
            14, 4, 6, 7, 5, 8, 1, 11, 12, 6, 5, 1, 12, 8, 10, 11, 16, 9,
            15, 13, 14, 7, 2, 4, 3, 7, 10, 8, 9, 13, 11, 1, 2, 14, 16, 5,
            12, 4, 6, 3, 15, 13, 11, 12, 14, 15, 4, 7, 5, 10, 1, 3, 6, 16,
            8, 2, 9, 1, 16, 2, 4, 14, 6, 10, 3, 15, 13, 8, 9, 5, 12, 7, 11,
            15, 6, 3, 5, 16, 9, 12, 8, 7, 11, 4, 2, 14, 13, 10, 1],
            ])
        
        onehot = self.solver_4x4.list_to_onehot(x)

        self.solver_4x4.set_variables_onehot(onehot)
        acc = self.solver_4x4.get_accuracy()
        self.assertTrue(acc)

        partial_acc = self.solver_4x4.get_partial_accuracy()
        self.assertEqual(partial_acc, 1)


class TestConsformerStructure(unittest.TestCase):
    def setUp(self):
        # self.tmp = "deededededededededed"
        pass

    def tearDown(self):
        pass

    def test_3x3_dataloader_is_defined(self):
        # print("=========", self.tmp)
        data_range = "39_50" # 47_64 apres
        # data_range = "65_80"
        train_data, train_data_labels, test_data, test_data_labels = load_datasets_torch(
            train_data_path_x = f"../Consformer/data/sudoku/sudoku_{data_range}_train.pt",
            train_data_path_y = f"../Consformer/data/sudoku/labels_{data_range}_train.pt",
            test_data_path_x = f"../Consformer/data/sudoku/sudoku_{data_range}_test.pt",
            test_data_path_y = f"../Consformer/data/sudoku/labels_{data_range}_test.pt",
        )
        self.assertIsNotNone(train_data)
        self.assertIsNotNone(train_data_labels)
        self.assertIsNotNone(test_data)
        self.assertIsNotNone(test_data_labels)

    def test_consformer_is_defined(self):
        args = {}
        params = get_hyperparameters(9, args)
        cons = build_consformer(params, "")
        self.assertIsNotNone(cons)

    def test_list_to_onehot(self):
        self.vars = intvar(1, 4, shape=(4), name="vars")
        self.model = Model(
            [AllDifferent(row) for row in self.vars],
        )
        solver = CPM_consformer(self.model)
        onehot = solver.list_to_onehot([[1,2,3,4]])
        target = torch.tensor([[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]])
        self.assertEqual(onehot.shape, target.shape)
        self.assertTrue(torch.all(onehot.flatten() == target.flatten()))


class TestAllDiffLoss(unittest.TestCase):
    def setUp(self):
        self.vars = intvar(1, 5, shape=(2, 5), name="vars")
        self.model = Model(
            [AllDifferent(row) for row in self.vars],
        )
        self.loss = CustomGenericLoss(self.model.constraints)
        self.solver = CPM_consformer(self.model)

    def tearDown(self):
        pass

    def test_all_diff_solved(self):
        x = [[1, 2, 3, 4, 5]]
        x_onehot =  self.solver.list_to_onehot(x)
        loss = self.loss.alldifferent_loss(x_onehot)
        self.assertEqual(loss, 0)

        x = [[4, 1, 2, 3, 5]]
        x_onehot =  self.solver.list_to_onehot(x)
        loss = self.loss.alldifferent_loss(x_onehot)
        self.assertEqual(loss, 0)


    def test_losses_avg_over_batch(self):
        x = [[4, 1, 3, 3, 2], [1, 2, 3, 4, 5]]
        x_onehot =  self.solver.list_to_onehot(x)
        loss = self.loss.alldifferent_loss(x_onehot)
        x = [[4, 1, 3, 3, 2], [1, 2, 3, 3, 5]]
        x_onehot =  self.solver.list_to_onehot(x)
        loss_double = self.loss.alldifferent_loss(x_onehot)
        self.assertEqual(loss_double, 2*loss)
        

    # TODO: this test till be useful when having implemented the all_different for m>n
    # def test_all_diff_with_larger_domain_than_vars(self):
    #     x = [[4, 1, 3]]
    #     x_onehot =  self.solver.list_to_onehot(x)
    #     loss = self.loss.alldifferent_loss(x_onehot)
    #     self.assertEqual(loss, 0)


    def test_all_diff_with_logits(self):
        x = torch.tensor([[
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            ]]).to(torch.float)
        loss = self.loss.alldifferent_loss(x).item()
        self.assertEqual(loss, 0)

        
        x = torch.tensor([[
            [0.9, 0.1, 0, 0, 0],
            [0.9, 0.1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            ]]).to(torch.float)
        loss = self.loss.alldifferent_loss(x).item()
        self.assertAlmostEqual(loss, (0.8**2 + 0.8**2)/5, places=5)
        
        # TODO: This test passes according to the alldiff's relaxation
        #       defined by Consformer, but maybe should not,
        #       as we are getting no gradient signal when variables
        #       are perfectly undecided (all parts equal in the one-hot encoding)
        # x = torch.tensor([[
        #     [1/5, 1/5, 1/5, 1/5, 1/5],
        #     [1/5, 1/5, 1/5, 1/5, 1/5],
        #     [1/5, 1/5, 1/5, 1/5, 1/5],
        #     [1/5, 1/5, 1/5, 1/5, 1/5],
        #     [1/5, 1/5, 1/5, 1/5, 1/5],
        #     ]]).to(torch.float)
        # loss = self.loss.alldifferent_loss(x).item()
        # print("Loss: ", loss)
        # self.assertEqual(loss, 0)


if __name__ == '__main__':
    unittest.main()


import torch
# import torch.nn.functional as F
from torch import nn
from abc import abstractmethod

# from cpmpy.solvers.consformer import CPM_consformer
from cpmpy.expressions.globalconstraints import GlobalConstraint
from cpmpy.expressions.core import Expression
from cpmpy.transformations.get_variables import get_variables
from natsort import natsorted


class CustomGenericAccuracy():
    def __init__(self, solver):
        super(CustomGenericAccuracy, self).__init__()
        self.solver = solver

    # # Helper function to extract rows, columns, and 3x3 subgrids
    # def extract_sudoku_segments(self, x):
    #     """
    #     takes in one hot predictions of the model, size (batch_size, seq_len (81), embed_size (9))
    #     returns rows, columns, and 3x3 subgrids of the input each of size
    #     (batch_size, sub_seq_count (9 rows/cols/grids), sub_seq_len (9 in each row/col/grid), embed_size(onehot 9))
    #     to calculate the loss for each batch
    #     """

    #     batch_size, seq_len, embed_size = x.size()
    #     rows = x.view(batch_size, 9, 9, embed_size)
    #     columns = rows.permute(0, 2, 1, 3)  # (batch_size, 9, 9, embed_size)

    #     grids = []
    #     for i in range(3):
    #         for j in range(3):
    #             grid = rows[:, i*3:(i+1)*3, j*3:(j+1)*3, :]  # Shape: (batch_size, 3, 3, embed_size)
    #             grids.append(grid)
    #     # TODO: check that stack/view work as planned for proper grid accuracy calculation
    #     grids = torch.stack(grids, dim=1)  # (batch_size, 9, 3, 3, embed_size)
    #     grids = grids.view(batch_size, 9, 9, embed_size)

    #     return rows, columns, grids

    # def _batch_acc(self, x):
    #     """
    #     x has size (batch_size*sub_seq_count, seq_len (9), embed_size (9))
    #     calculate the accuracy of x where the accuracy is defined as
    #     the count of how many all diff is satisfied (ie all 9 values must all be 1)
    #     there are 27 all diff constraints per sudoku instance
    #     """

    #     max_indices = torch.argmax(x, dim=-1, keepdim=True)
    #     predictions_one_hot = torch.zeros_like(x)
    #     predictions_one_hot.scatter_(-1, max_indices, 1)
    #     x = predictions_one_hot

    #     x_sum_seq = x.sum(dim=1)
    #     target = torch.ones_like(x_sum_seq)

    #     acc_loose = torch.sum(x_sum_seq == target)

    #     acc = torch.all(x_sum_seq == target, dim=-1).float()
    #     acc = torch.sum(acc)

    #     return (acc, acc_loose)

    def get_accuracy(self, predictions):
        """
        computes the accuracy based on the evaluation of the constraints
        output has size (batch_size, seq_len (81), embed_size (9))
        """
        batch_size = predictions.shape[0]
        constraint_count = len(self.solver.constraints)
        acc = torch.tensor(0)

        for b in range(batch_size):
            self.solver.set_variables_onehot(predictions[b])
        # acc is the # of correct constraints
            acc += sum([(1 if c.value() else 0) for c in self.solver.constraints])

        # Constraint accuracy is normalized w.r.t. the number of constraints of the problem
        return (acc / constraint_count), batch_size
    
    #     rows, columns, grids = self.extract_sudoku_segments(predictions)

    #     batch_size, sub_seq_count, sub_seq_len, embed_size = rows.size()
    #     combined_size = batch_size * sub_seq_count

    #     accs = [self._batch_acc(rows.reshape(combined_size, sub_seq_len, embed_size)),
    #             self._batch_acc(columns.reshape(combined_size, sub_seq_len, embed_size)),
    #             self._batch_acc(grids.reshape(combined_size, sub_seq_len, embed_size))]

    #     acc, acc_loose = 0, 0
    #     for a in accs:
    #         acc += a[0]
    #         acc_loose += a[1]

    #     # acc is the # of correct all-diff (max is 27),
    #     return acc, batch_size

    def get_accuracy_exact(self, predictions, labels, masks):
        """
        if labels are available for the task, use this function to get the exact accuracy using the labels
        output has size (batch_size, seq_len, embed_size)
        """
        batch_size, _, _ = predictions.size()

        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions)
        predictions_one_hot.scatter_(-1, max_indices, 1)
        predictions = predictions_one_hot

        labels_batch_size, _, _ = labels.size()

        correct = predictions == labels
        acc_ex = torch.sum(torch.all(correct[masks], dim=-1))
        acc_ex_whole = torch.sum(torch.all(correct.view(batch_size, -1), dim=-1))

        return acc_ex, acc_ex_whole, labels_batch_size


    # def _batch_acc_per_instance(self, x):
    #     """
    #     x has size (batch_size*sub_seq_count, seq_len (9), embed_size (9))
    #     calculate the accuracy of x
    #     """
    #     # x = torch.round(x)

    #     x_sum_seq = x.sum(dim=1)  # batch_size*sub_seq_count, seq_len
    #     target = torch.ones_like(x_sum_seq)

    #     acc = torch.all(x_sum_seq == target, dim=-1).float()
    #     return acc

    # # TODO: seems to be "true" accuracy in terms of CSP satisfaction
    # def get_per_instance_accuracy(self, predictions):
    #     """
    #     this returns a binary tensor that indicates if each prediction in the batch is correct or not
    #     predictions has size (batch_size, seq_len (81), embed_size (9))
    #     """

    #     max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
    #     predictions_one_hot = torch.zeros_like(predictions)
    #     # TODO: check if this formula is actually equicalent to the paper's relaxation of alldifferent?
    #     # if no 9s for ex., seems ok cuz |1-0| = 1... but if 2 9s |1-2|=1 NOT EQ |1-1| like here! (cuz scatter could overwrite! "warning When indices are not unique, the behavior is non-deterministic")
    #     predictions_one_hot.scatter_(-1, max_indices, 1)
    #     predictions = predictions_one_hot

    #     # TODO: investigate if "grids" / "box accuracy" is actually good, because it seems
    #         # to take values from all over the grid (is it equivalent?)
    #     rows, columns, grids = self.extract_sudoku_segments(predictions)
    #     tmp_rows, tmp_cols, tmp_grids = \
    #         torch.argmax(rows[0], dim=-1, keepdim=True)+1, \
    #         torch.argmax(columns[0], dim=-1, keepdim=True)+1, \
    #         torch.argmax(grids[0], dim=-1, keepdim=True)+1

    #     batch_size, sub_seq_count, sub_seq_len, embed_size = rows.size()
    #     combined_size = batch_size * sub_seq_count

    #     row_acc = self._batch_acc_per_instance(rows.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size, sub_seq_count)
    #     col_acc = self._batch_acc_per_instance(columns.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size, sub_seq_count)
    #     box_acc = self._batch_acc_per_instance(grids.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size, sub_seq_count)

    #     acc = torch.concat((row_acc, col_acc, box_acc), dim=-1)  # batch_size, 27
    #     instance_correct = torch.all(acc, dim=-1)

    #     return instance_correct


class CustomGenericLoss(nn.Module):
    def __init__(self, constraints: list[Expression] = []):
        super(CustomGenericLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.constraints = constraints
        self.var_list = list(get_variables(constraints))
        # TODO: check if there's a better way to order variables, when unnamed?!
        self.var_list = natsorted(self.var_list, key=lambda v: v.name)



    def extract_sudoku_segments(self, x):
        """
        takes in one hot predictions of the model, size (batch_size, seq_len (81), embed_size (9))
        returns rows, columns, and 3x3 subgrids of the input each of size
              (batch_size, sub_seq_count (9 rows/cols/grids), sub_seq_len (9 in each row/col/grid), embed_size(onehot 9))
        to calculate the loss for each batch, should use view and combine the first two dimensions
        """

        batch_size, seq_len, embed_size = x.size()

        rows = x.view(batch_size, 9, 9, embed_size)
        columns = rows.permute(0, 2, 1, 3)  # (batch_size, 9, 9, embed_size)

        grids = []
        for i in range(3):
            for j in range(3):
                # Extract the 3x3 block starting at (i*3, j*3)
                grid = rows[:, i*3:(i+1)*3, j*3:(j+1)*3, :]  # Shape: (batch_size, 3, 3, embed_size)
                grids.append(grid)

        grids = torch.stack(grids, dim=1)  # (batch_size, 9, 3, 3, embed_size)
        grids = grids.view(batch_size, 9, 9, embed_size)

        return rows, columns, grids

    @abstractmethod
    def alldifferent_loss(self, x):
        """
        batch loss should take in tensor of size (n, seq_len, embed_size)
        and assume that each item in seq_len is all different
        """
        # TODO: this loss function assumes seq_len==embed_size, should implement the other
        x_sum_seq = x.sum(dim=1) # TODO: check size of x_sum_seq, should be batch*subseq=size of a line/block*embed
        target = torch.ones_like(x_sum_seq)  # we want each number in x_sum_eq to be one
        loss = self.mse_loss(x_sum_seq, target)

        return loss

    def forward(self, predictions):
        """
        output has size (batch_size, seq_len, embed_size)
        """
        batch_size, n_vars, embed_size = predictions.size()
        loss = 0
        # combined_size = batch_size * n_vars
        for cons in self.constraints:
            mask = torch.zeros_like(predictions).to(torch.bool)
            # indexes = []
            for var in cons.args:
                idx  = self.var_list.index(var)
                mask[:,idx] = 1
            # https://stackoverflow.com/questions/63928630/how-to-retain-2d-or-more-shape-when-using-pytrorch-masked-select ?
            # TODO: this returns a 1D tensor. can it be view/reshape() as the proper size with batch_size x n_vars x embed_size?
            #       also, might need to manually broadcast(/scatter?) the mask selecting variables, so that the dimensions of one-hot follow selection.
                    # OR just bring back to regular numbers here, seeing as there shouldnt be any undefined at the point where loss is evaluated
            constrained_subset = torch.masked_select(predictions, mask).reshape(batch_size, -1, embed_size)

            if isinstance(cons, GlobalConstraint) and cons.name == 'alldifferent':
                loss += self.alldifferent_loss(constrained_subset)
                # TODO: if refactoring loss logic to be directly in constraint object, should be here:
                # loss += cons.get_training_loss(constrained_subset)
            else:
                raise Exception(f"Constraint of name {cons.name} is unknown")

        # Average the loss over the batch
        return loss / batch_size


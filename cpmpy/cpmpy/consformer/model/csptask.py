import torch

from abc import ABC, abstractmethod
from torch.utils.data import DataLoader, TensorDataset

# TODO: create a child of CSPTask for generic problem task
class CSPTask(ABC):
    def __init__(self, loss_fn, acc_fn, task_name, has_labels):
        self.loss_fn = loss_fn
        self.acc_fn = acc_fn
        self.task_name = task_name
        self.has_labels = has_labels

    @abstractmethod
    def get_data_loaders(self, *args, **kwargs):
        pass

    @abstractmethod
    def get_constraint_graph_adj_mat(self, *args, **kwargs):
        pass

    @abstractmethod
    def calculate_loss_and_accuracy(self, *args, **kwargs):
        pass



class GenericTask(CSPTask):

    def __init__(self, loss_fn, acc_fn, task_name="generic", has_labels=False):
        super().__init__(loss_fn, acc_fn, task_name, has_labels)
        # self.constraints = constraints

    def calculate_loss_and_accuracy(self, predictions, constraint_graphs, var_inds, predictions_all=None, labels=None):
        loss = self.loss_fn(predictions)
        constraint_acc, total_predictions = self.acc_fn.get_accuracy(predictions)

        total_cell_predictions = torch.sum(var_inds).item()  # number of variables predicted

        if labels is not None:
            if predictions_all is not None:
                #TODO: check what this actually did, and if will ever be used for generic or can be removed
                correct_cell_predictions, instances_solved, _ = self.acc_fn.get_accuracy_exact(predictions_all, labels, var_inds)
            else:
                correct_cell_predictions, instances_solved, _ = self.acc_fn.get_accuracy_exact(predictions, labels, var_inds)

            return loss, {
                "constraint_accuracy": (constraint_acc, total_predictions),
                "label_accuracy": (correct_cell_predictions, total_cell_predictions),
                "instance_label_accuracy": (instances_solved, total_predictions),
                # note, the accuracy reported for sudoku in the paper is the instance accuracy
            }
        
        return loss, {
            "constraint_accuracy": (constraint_acc, total_predictions),
        }
        
    def get_data_loaders(self, *args, **kwargs):
        pass

    def get_constraint_graph_adj_mat(self, *args, **kwargs):
        pass


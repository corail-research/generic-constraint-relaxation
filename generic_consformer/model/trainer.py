import torch
import torch.nn as nn
import time
import os

from torch import optim
from torch import Tensor, BoolTensor

from ..instance import CPM_instance
from .solvers import random_assignment
from .criterion import build_augmented_predictions_batched, split_augmented_predictions, calculate_accuracy, calculate_sequential_loss, calculate_parallel_loss, compute_quad_regularizer_penalty, compute_lin_regularizer_penalty

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        train_loader: torch.utils.data.DataLoader,
        has_labels: bool,
        test_loader: torch.utils.data.DataLoader,
        optimizer: optim.Optimizer | None = None,
        scheduler = None,
        num_epochs: int = 1000,
        learning_rate: float = 0.001,
        log_interval: int = 10,
        acc_in_train: bool = True,
        model_name: str = "model",
        model_save_path: str = "",
        hyperparams: dict = {},
        train_cpm_instances: list[CPM_instance]=[],
        test_cpm_instances: list[CPM_instance]=[]
    ):
        """
        Initializes the Trainer object with all necessary components.
        """
        self.device = device
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.has_labels = has_labels
        self.test_loader = test_loader
        self.num_epochs = num_epochs
        self.log_interval = log_interval
        self.acc_in_train = acc_in_train
        self.model_name = model_name
        self.model_save_path = model_save_path
        self.hyperparams = hyperparams
        
        # For heterogenous domains
        self.domain_encoding = hyperparams["domain_encoding"]
        # Used for dynamic instances, when parallelism is not possible
        self.assignment_augment_factor = hyperparams["assignment_augment_factor"]
        self.quad_regularizer_coef = self.hyperparams["quad_regularizer_coef"]
        self.lin_regularizer_coef = self.hyperparams["lin_regularizer_coef"]
        self.batch_size = hyperparams["batch_size"]

        # Optimizer and scheduler
        self.optimizer = optimizer if optimizer else optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = scheduler

        self.train_cpm_instances = train_cpm_instances
        self.test_cpm_instances = test_cpm_instances

    def _get_var_indices(self, x:Tensor, padding_mask:BoolTensor):
        """
        x has size (batch_size, seq_len, embedding_size)
        padding_mask has size (batch_size, seq_len), is True for padding elements
        we want to mask of size (batch_size, seq_len) representing the items need to be masked (ie the variables not yet assigned)
        in the tensor, they are represented by a embedding consisting only of zeros
        """
        mask = torch.sum(x, dim=-1) == 0  # check if none of the elements is 1 (i.e., sum is 0)
        return mask & (~padding_mask)


    def _run_epoch_iter(self, loader, cpm_instances: list[CPM_instance], phase: str, iters=1):
        # """
        # Runs a single epoch with iterative calling specified by iter for the given phase: 'training', 'validation', or 'test'.
        # """
        # Sanity checks:
        is_static_instance = len(cpm_instances) == 1
        assert is_static_instance or (len(loader.dataset) == len(cpm_instances))
        assert loader.batch_size == self.batch_size

        is_train = phase == 'training'
        self.model.train() if is_train else self.model.eval()
        total_loss = 0.0
        num_batches = 0
        epoch_stats: dict[str, dict[str, float]] = {}

        with torch.set_grad_enabled(is_train):
            for i,batched_data_instance in enumerate(loader):
                # HERE: instance should be just individual instance / list len 1 if static problem
                # but if dynamic problem, then should be sublist of cpm_instances of len(batch_size), and at proper offset wrt data_instance

                # A static problem (dataset specified by user, or synthetic)
                # A dynamic problem, with dataset specified (or previously generated as empty)
                batch_instances = cpm_instances if is_static_instance else cpm_instances[i*loader.batch_size:(i+1)*loader.batch_size]
                avg_batch_loss, epoch_stats = self._run_single_batch(batched_data_instance, batch_instances, is_train, iters, epoch_stats)
                total_loss += avg_batch_loss
                num_batches += 1

            # compute final accuracies
            avg_loss = total_loss / num_batches
            epoch_results = {
                name: stats["correct"] / stats["total"]
                for name, stats in epoch_stats.items()
            }

            # print summary
            metrics_str = " ".join(f"{k}={v:.4f}" for k, v in epoch_results.items())
            print(f"{phase.title()} loss={avg_loss:.4f} {metrics_str}")

            return avg_loss, epoch_results        

    
    def _run_single_batch(self, batched_data_instance, cpm_instances: list[CPM_instance], is_train: bool, iters=1, epoch_stats: dict[str, dict[str, float]] = {}):
        # Method recap for documentation:
        #     if batchsize=512 and augment=1: parallel inference over 512, but sequential loss calc
        #     if batchsize=1 and augment=500: parallel inference over 500 assigns of same instance, and parallel loss calc 
        #         (BUT gradients have less statistical averaging so more variance in training)
        #     if all=1: individual everything, and gradients update after every instance,
        #     if all = 32: parallel inference over 1024 (32*32), 
        #         then a sequential sum of 32 losses, each parallel over 32 assignments, and gradients averaged over all 1024 inferences

        is_static_instance = len(cpm_instances) == 1
        compute_accuracy = (not is_train) or self.acc_in_train

        if self.has_labels:
            batched_inputs, batched_labels, batched_constraint_graphs, batched_var_inds, batched_padding_mask, batched_domain_mask, batched_domain_features = batched_data_instance
        else:
            batched_inputs, batched_constraint_graphs, batched_var_inds, batched_padding_mask, batched_domain_mask, batched_domain_features = batched_data_instance
            batched_labels = None

        # Data is redimensioned to be augmented if an assignment_augment_factor is specified.
            # When using a static instance, the batch elements are equivalent 
            # to assignments of said static instance.
        batched_inputs = batched_inputs.unsqueeze(0 if is_static_instance else 1)
        batched_constraint_graphs = batched_constraint_graphs.unsqueeze(0 if is_static_instance else 1)
        batched_var_inds = batched_var_inds.unsqueeze(0 if is_static_instance else 1)
        batched_padding_mask = batched_padding_mask.unsqueeze(0 if is_static_instance else 1)
        batched_domain_mask = batched_domain_mask.unsqueeze(0 if is_static_instance else 1)
        batched_domain_features = batched_domain_features.unsqueeze(0 if is_static_instance else 1)
        if batched_labels is not None:
            batched_labels = batched_labels.unsqueeze(0 if is_static_instance else 1)

        # Augment data following the assignment augmentation factor
        batched_inputs = batched_inputs.repeat(1, self.assignment_augment_factor, 1, 1)
        batched_constraint_graphs = batched_constraint_graphs.repeat(1, self.assignment_augment_factor, 1, 1)
        batched_var_inds = batched_var_inds.repeat(1, self.assignment_augment_factor, 1)
        batched_padding_mask = batched_padding_mask.repeat(1, self.assignment_augment_factor, 1)
        batched_domain_mask = batched_domain_mask.repeat(1, self.assignment_augment_factor, 1, 1)
        batched_domain_features = batched_domain_features.repeat(1, self.assignment_augment_factor, 1, 1)
        batched_labels = batched_labels.repeat(1, self.assignment_augment_factor, 1, 1) \
                            if batched_labels is not None else [None for _ in range(batched_inputs.shape[0])]

        #  if there are unfilled variables, intialize randomly
        unfilled_inds = self._get_var_indices(batched_inputs, batched_padding_mask)
        if torch.any(unfilled_inds):
            random_assign = random_assignment(batched_inputs, batched_domain_mask, self.hyperparams.get("hard_random_init", False))
            batched_inputs[unfilled_inds] = random_assign[unfilled_inds]

        assert len(batched_inputs.shape) == 4
        batch_size = batched_inputs.shape[0]
        augment_factor = batched_inputs.shape[1]
        seq_len = batched_inputs.shape[2]
        emb_dim = batched_inputs.shape[3]
        metadata_size = batched_domain_features.shape[3]
        # Generate predictions in a loop
        inputs_iter = batched_inputs.view(-1, seq_len, emb_dim)
        for iter_step in range(iters):
            batched_generator_preds_onehot, out_logits = self.model(
                inputs_iter, batched_constraint_graphs.view(-1, seq_len, seq_len),
                batched_var_inds.view(-1, seq_len), padding_mask=batched_padding_mask.view(-1, seq_len),
                domain_mask=batched_domain_mask.view(-1, seq_len, emb_dim),
                domain_features=batched_domain_features.view(-1, seq_len, metadata_size)
            )
            inputs_iter = batched_generator_preds_onehot
        
        batched_generator_preds_onehot = batched_generator_preds_onehot.unsqueeze(1).view_as(batched_inputs)
        
        total_batch_loss = torch.tensor(0.0, device=self.device)
        use_nested_loss_dim = self.hyperparams.get("use_nested_loss_dim", False)
        log_loss = self.hyperparams.get("log_loss", False)
        # Synthetic variables of all instances at once: (X, P) concatenated along the rows (instances have different sizes, no padding)
        packed_preds = build_augmented_predictions_batched(batched_generator_preds_onehot, cpm_instances, self.hyperparams["loss_dim"], use_nested_loss_dim)
        total_batch_loss += calculate_parallel_loss(packed_preds, cpm_instances, self.hyperparams["loss_dim"], log_loss=log_loss)
        aug_preds = split_augmented_predictions(packed_preds, cpm_instances)  # one (X, P) view per instance

        for idx, (var_inds, labels, generator_preds_onehot, aug_pred, padding_mask, domain_mask) in enumerate(zip(
            batched_var_inds, batched_labels, batched_generator_preds_onehot, aug_preds, batched_padding_mask, batched_domain_mask
            )):
            # generator_preds_onehot: base predictions (A, seq_len, emb_dim), used for regularizers and accuracy
            # aug_pred: (X, P) with X (A, n_int_rows, aug_emb_dim): base + non-boolean synthetic vars, used for the sequential constraint losses
            # Loss and metrics computation
            _loss = calculate_sequential_loss(aug_pred[0], cpm_instances[idx], self.hyperparams["loss_dim"], bool_probs=aug_pred[1], log_loss=log_loss)

            if self.quad_regularizer_coef != 0: # TODO: find proper name for regularizer
                _loss += self.quad_regularizer_coef * compute_quad_regularizer_penalty(generator_preds_onehot, var_inds, padding_mask)
            if self.lin_regularizer_coef != 0: # TODO: find proper name for regularizer
                _loss += self.lin_regularizer_coef * compute_lin_regularizer_penalty(generator_preds_onehot, var_inds, padding_mask)

            total_batch_loss += _loss.to(self.device)

            if compute_accuracy:
                batch_metrics = calculate_accuracy(generator_preds_onehot, cpm_instances[idx], var_inds, labels=labels)
                # update every metric accumulator
                for name, (correct, total) in batch_metrics.items():
                    stats = epoch_stats.setdefault(name, {"correct": 0.0, "total": 0.0})
                    stats["correct"] += correct  # or .sum()
                    stats["total"] += total

            avg_batch_loss = total_batch_loss / (batch_size * augment_factor)

        if is_train:
            self.optimizer.zero_grad()
            avg_batch_loss.backward()
            self.optimizer.step()
            if self.scheduler:
                self.scheduler.step()

        return avg_batch_loss.item(), epoch_stats


    def _create_empty_logs(self, model):
        logs = {}
        # logs["train_time_cumul"] = [0]
        logs["train_time_epoch"] = []
        logs["train_loss"] = []
        logs["train_constraint_accuracy"] = []

        # logs["val_time_cumul"] = [0]
        logs["val_time_epoch"] = []
        logs["val_loss"] = []
        logs["val_constraint_accuracy"] = []

        if self.has_labels:
            logs["train_label_accuracy"] = []
            logs["train_instance_label_accuracy"] = []

            logs["val_label_accuracy"] = []
            logs["val_instance_label_accuracy"] = []
        
        logs["params"] = sum([p.numel() for p in model.parameters()])
        logs["learnable_params"] = sum([p.numel() for p in model.parameters() if p.requires_grad])

        return logs


    def train(self):
        """
        Runs the full training loop
        """
        logs = self._create_empty_logs(self.model)
        best_test_loss = float('inf')
        training_start_time = time.time()
        for epoch in range(1, self.num_epochs + 1):
            print(f"\nEpoch {epoch}/{self.num_epochs}")

            start_time = time.time()
            train_loss, epoch_stats= self._run_epoch_iter(self.train_loader, self.train_cpm_instances, 'training', 1)
            time_epoch = time.time() - start_time

            self.log_epoch(logs, train_loss, epoch_stats, time_epoch, phase="train")

            print("Epoch duration:", logs["train_time_epoch"][-1])


            if self.scheduler:
                self.scheduler.step()

            if self.test_loader and (epoch % self.log_interval == 0 or epoch == 1 or epoch == self.num_epochs):
                start_time = time.time()
                test_loss, test_epoch_stats = self._run_epoch_iter(self.test_loader, self.test_cpm_instances, 'test', 10)
                time_epoch = time.time() - start_time

                self.log_epoch(logs, test_loss, test_epoch_stats, time_epoch, phase="val")
                if (test_loss < best_test_loss or epoch == 1):
                    best_test_loss = test_loss
                    torch.save(self.model.state_dict(), os.path.join(self.model_save_path + f"_best"))

                    current_time = time.time() - training_start_time
                    print(f"Best model saved in {current_time} seconds at epoch {epoch}")

            elif (not self.test_loader) and epoch == self.num_epochs:
                    torch.save(self.model.state_dict(), os.path.join(self.model_save_path + f"_best"))
                    current_time = time.time() - training_start_time
                    print(f"None or empty validation set specified! Final model saved as 'best' model, in {current_time} seconds at epoch {epoch}")

        torch.save(self.model.state_dict(), os.path.join(self.model_save_path + "_final"))
        print("\nTraining complete.")
        del self.optimizer
        del self.model
        del self.train_loader
        del self.test_loader

        return logs
    
    def log_epoch(self, logs, loss, epoch_stats, time_epoch, phase):
        epoch_stats_log = {
            f"{phase}_{k}": v.item()
            for k,v in epoch_stats.items()
        }
        epoch_stats_log[f"{phase}_time_epoch"] = time_epoch
        epoch_stats_log[f"{phase}_loss"] = loss

        for k,v in epoch_stats_log.items():
            logs[k].append(v)

    # TODO: a dedicated function to automatically evaluate by time might be useful
    # def evaluate_by_time_single_instance(self, loader, phase: str = 'test', time_limits=[1]):
    #     """
    #     Run the model on a single instance iteratively until a time limit is reached.
    #     """
    #     pass

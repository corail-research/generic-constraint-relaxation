import torch
import torch.nn as nn
import time
import os

from torch import optim
from torch import Tensor, BoolTensor
import wandb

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
        visualize: bool = False,
        model_save_path: str = "",
        hyperparams: dict = {},
        train_log: bool = False,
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
        self.visualize = visualize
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

        # Start a new wandb run to track this script.
        self.train_log = train_log
        if self.train_log:
            self.wandb_run = wandb.init(
                # Set the wandb entity where your project will be logged (generally your team name).
                entity="sigma-signup-polytechnique",
                # Set the wandb project where this run will be logged.
                project="consformer-heterogenous-test",
                # Track hyperparameters and run metadata.
                config=hyperparams,
                reinit=True,
            )
            self.wandb_run.config["architecture"] = "Transformer"
        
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
        # temp? :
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

        # TODO: add domain_features (if activated with hyperparam like labels? else just always "activate" but give 0s..? nvm cuz linear layer right? but unbiased so idk)

        # TODO: possibly even, eventually, an overhaul w/ a more dynamic batch/unbatch?? or at least keep list so can do all the unsqueeze/repeat/... dynamically (looking at # of dims) so save all these lines and future additions like domain features
        # (idem for consformer solver file, see todo about "overhaul")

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
        # TODO: check that inputs here are properly == [0,...,0] at onehot dim, when unset
        unfilled_inds = self._get_var_indices(batched_inputs, batched_padding_mask)
        if torch.any(unfilled_inds):
            # TODO: BRAINST: create one rando assignement (A=1)
            # !! random assignment needs to be clamped/filtered with variable's domain in hetdom!

            # TODO: hetdom need to input the info on domains here for ideas #1 and #2!
            #       ex. the allowed onehot filter mask (or domain lbs/ubs per-variable, then convert to mask)
            #       filter before softmax, but replace with -inf and NOT 0, cuz softmax!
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
            # TODO: hetdom, filter has to be done again either at end of self.model()'s forward fx, or here directly on b_gen_preds_onehot
            #       MAYBE should be in model forard() fx, cuz ideally should be aplpied applied before softmax to retain property that sum()==0?!
            # ANYWHO haven't yet checked model fx in detail with todos, especially argmax stuff
            #   once all checked out, decide if we filter inside and/or right here / before calling model() / and/or after model()?
            batched_generator_preds_onehot, out_logits = self.model(
                inputs_iter, batched_constraint_graphs.view(-1, seq_len, seq_len),
                batched_var_inds.view(-1, seq_len), padding_mask=batched_padding_mask.view(-1, seq_len),
                domain_mask=batched_domain_mask.view(-1, seq_len, emb_dim),
                domain_features=batched_domain_features.view(-1, seq_len, metadata_size)
            )
            inputs_iter = batched_generator_preds_onehot
        
        batched_generator_preds_onehot = batched_generator_preds_onehot.unsqueeze(1).view_as(batched_inputs)
        
        total_batch_loss = torch.tensor(0.0, device=self.device)

        # *** for idea #2, maybe we could also merge into a domain (NOT concatenated) specifically for calling loss functions,
        # while the previous regular transformer inferences use the concatenated super-dictionary 
        # [also mentioned in comment below, see that, need to decide where to do if keeping this idea]

        # Iterate over sub-batches, represents augmented instance if dynamic problem, else equivalent to the whole batch
        # batched_X: shape static|dynamic = (1|B, B|A, seq_len, emb_dim)

        # TODO: cleanup/opti find a way of pre-filtering, so that if no sequential constraints just skip for loop!
        #       ex. by saving the cons_types list in preprocessing, then just doing 
        #       a simple set difference(/intersection) to determine if we can just skip this (/idem for parallel fx)
        # cons_types = extract_constraint_names(instances) ... (done in parallel already)
        # if (cons_types & PARALLELIZABLE_CONSTRAINTS) / (cons_types - (?) PARALLELIZABLE_CONSTRAINTS) is empty etc... ?

        # TODO:     domhet check if needs special masks/objects for these accuracy/loss functions
        #           (mb not, if model always infers a valid onehot with mask??)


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

            # *** mb for hetdom idea #2, we could have a conversion fx here that takes meta-domains and translates them into a #1-like merged domain
            # preds onehot = ...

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
        if self.train_log:
            self.wandb_run.config["params"] = logs["params"]
            self.wandb_run.config["learnable_params"] = logs["learnable_params"]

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
                # TODO: confirm: this means that accuracy is actually running 10 iters?
                test_loss, test_epoch_stats = self._run_epoch_iter(self.test_loader, self.test_cpm_instances, 'test', 10)
                time_epoch = time.time() - start_time

                self.log_epoch(logs, test_loss, test_epoch_stats, time_epoch, phase="val")
                # test_accuracy = test_epoch_stats["constraint_accuracy"]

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

        if self.train_log:        
                self.wandb_run.log(epoch_stats_log)

    # TODO: review if evaluate by time single instance is still useful (removed code, function declaration from og consformer)
    # def evaluate_by_time_single_instance(self, loader, phase: str = 'test', time_limits=[1]):
    #     """
    #     Run the model on a single instance iteratively until a time limit is reached.
    #     """
    #     pass

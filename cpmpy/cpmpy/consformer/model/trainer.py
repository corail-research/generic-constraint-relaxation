import torch
import torch.nn as nn
import time
import os

from torch import optim
from torch import Tensor, BoolTensor
import wandb

from ..instance import CPM_instance
from .criterion import calculate_accuracy, calculate_sequential_loss, calculate_parallel_loss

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
        # Used for dynamic instances, when parallelism is not possible
        self.assignment_augment_factor = hyperparams["assignment_augment_factor"]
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
                project="consformer-dynamic-constraints-wip",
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

    # def _run_epoch_iter(self, loader, cpm_instances: list[CPM_instance], phase: str, iters=1):
    #     pass        

    # def _run_epoch_iter_parallel_instances(self, loader, cpm_instances: list[CPM_instance], phase: str, iters=1):
    #     # TODO: for now, will have to be something like for each instance, call static instance for it with a fake loader of 1 batch? 
    #     # or at least call the inside of the static function, cuz we don't want to duplicate the stat taking

    #     # TODO: data_instance is already batched by batch_size*var_count*domain, so this loop does not work.
    #     # for data_instance, instance in zip(loader, cpm_instances):
    #     all_loss = []
    #     all_num_batches = []
    #     all_epoch_stats = []

    #     for i, instance in enumerate(cpm_instances):
    #         data_instance = loader[i] # TODO: fix this, WILL CRASH because is a batched dataset
    #         # inputs, labels, constraint_graphs, var_inds = data_instance
    #         # unbatched_data_instance = (inputs, labels, constraint_graphs, var_inds)
    #         loss, num_batches, epoch_stats = self._run_single_batch([data_instance], [instance], phase, iters)
    #         all_loss.append(loss)
    #         all_num_batches.append(num_batches)
    #         all_epoch_stats.append(epoch_stats)

        
    #     avg_loss = sum(all_loss) / sum(all_num_batches)
    #     # compute final accuracies
    #     aggregated_epoch_stats = {}
    #     for epoch_stat in all_epoch_stats:
    #         for name, stats in epoch_stat.items():
    #             if name not in aggregated_epoch_stats:
    #                 aggregated_epoch_stats[name] = {"correct": 0.0, "total": 0.0}
    #             aggregated_epoch_stats[name]["correct"] += stats["correct"]
    #             aggregated_epoch_stats[name]["total"] += stats["total"]

    #     epoch_results = {
    #         name: stats["correct"] / stats["total"]
    #         for name, stats in aggregated_epoch_stats.items()
    #     }

    #     # print summary
    #     metrics_str = " ".join(f"{k}={v:.4f}" for k, v in epoch_results.items())
    #     print(f"{phase.title()} loss={avg_loss:.4f} {metrics_str}")

    #     return avg_loss, epoch_results

            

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

        # for model in cpm_models:
        # for idx in range(max(len(loader), len(cpm_instances))):
                # data = torch.zeros((len(models), var_count))    #, domain_size))

        # TODO: need to be able to differentiate
        #       when the constraints are "extensible" through dimension I, or need to iterate over each one independantly 
        #       (for now, until cleaner parallelization)
        # 
        # then eventually we might have logic to either preprocess some adj_matrices/masks, 
        


        ############## here? differentiate between parallel loss, or static loss?
        # or at least for now, could use is_static_instance to determine what to do... but would also need to use whether data_augment is on or not?!




        # SO THE FLOW WILL BE:

        # (ex.)
        # - inference
        #     * if static or dynamic with parallel (coming soon), call on batch (B*size...)
        #     * if dynamic without parallel, loop over individual instances (1*size...)
        #         ** if with augmentation though, then re-create a batch by repeating data_instance completely along batch dimension?? for same instance (A*size),
        #         then call on this input (whether 1*size or A*size shouldnt matter)
        #         ex.
        #         augmented_data = batched_data_instance.unsqueeze(1).repeat(1, self.assignment_augment_factor, 1, 1)
        #         # theoretically, even if augmentfactor=1, still works no?
                
        #         if dynamic with parallel:
        #             unimplemented
                
        #         if dynamic without parallel:
        #             create augmented data (see above)
                
        #         # Optional for code readability:
        #         # if static call_static everything without for loop, instead of creating a list of len 1?
        #         # else: # aka dynamic no parall
        #         for data in augmented_data/static_data: # if static, augmented data is just len 1 (1*N*...)
        #                                                 # if dynamic, augmented data is len N (1*A*...)
        #             call_static_inference
        #             call static loss/accuracy
        #             (aggregate losses/acc)

        #         call backprop
        

        # - loss/accuracy
        #     * if static, call static loss on batch
        #     * if dynamic with parallel, call dynamic loss on batch (coming soon[TM])
        #     * if dynamic without parallel, loop over individual instances of inference (which might be 1*size, or A*size)
        #         and call **static** loss on batch of {1/A}*size...
                
        # - backprop
        #     * should be identical for all, right?
        #     (but statistics saving might change)
        #     * make sure that only called after whole batch is done
        # (so for future documentation/diagram, while no dynamic parall,
        #     if batchsize=512 and augment=1: parallel inference over 512, but sequential loss calc
        #     if batchsize=1 and augment=500: parallel inference over 500 assigns of same instance, and parallel loss calc 
        #         (BUT gradients have less statistical averaging so more variance in training)
        #     if all=1: individual everything, and gradients update after every instance,
        #     if all = 32: (could just ignore augmentation when batch size != 1), BUT
        #         for now i think I will be treating it as parallel inference over 1024 (32*32), 
        #         then a sequential sum of 32 losses, each parallel over 32 assignments, and gradients averaged over all 1024 inferences

        is_static_instance = len(cpm_instances) == 1
        compute_accuracy = (not is_train) or self.acc_in_train

        if self.has_labels:
            batched_inputs, batched_labels, batched_constraint_graphs, batched_var_inds, batched_padding_mask = batched_data_instance
            batched_labels = batched_labels.to(self.device)
        else:
            batched_inputs, batched_constraint_graphs, batched_var_inds, batched_padding_mask = batched_data_instance
            batched_labels = None

        # Data is redimensioned to be augmented if an assignment_augment_factor is specified.
            # When using a static instance, the batch elements are equivalent 
            # to assignments of said static instance.
        batched_inputs = batched_inputs.unsqueeze(0 if is_static_instance else 1)
        batched_constraint_graphs = batched_constraint_graphs.unsqueeze(0 if is_static_instance else 1)
        batched_var_inds = batched_var_inds.unsqueeze(0 if is_static_instance else 1)
        batched_padding_mask = batched_padding_mask.unsqueeze(0 if is_static_instance else 1)
        if batched_labels is not None:
            batched_labels = batched_labels.unsqueeze(0 if is_static_instance else 1)

        # Augment data following the assignment augmentation factor
        batched_inputs = batched_inputs.repeat(1, self.assignment_augment_factor, 1, 1)
        batched_constraint_graphs = batched_constraint_graphs.repeat(1, self.assignment_augment_factor, 1, 1)
        batched_var_inds = batched_var_inds.repeat(1, self.assignment_augment_factor, 1)
        batched_padding_mask = batched_padding_mask.repeat(1, self.assignment_augment_factor, 1)
        batched_labels = batched_labels.repeat(1, self.assignment_augment_factor, 1, 1) \
                            if batched_labels is not None else [None for _ in range(batched_inputs.shape[0])]

        batched_inputs = batched_inputs.to(self.device)
        batched_constraint_graphs = batched_constraint_graphs.to(self.device)
        batched_var_inds = batched_var_inds.to(self.device)
        batched_padding_mask = batched_padding_mask.to(self.device)

        #  if there are unfilled variables, intialize randomly
        # TODO: check that inputs here are properly == [0,...,0] at onehot dim, when unset
        unfilled_inds = self._get_var_indices(batched_inputs, batched_padding_mask)
        if torch.any(unfilled_inds):
            # TODO: BRAINST: create one rando assignement (A=1)
            random_assign = torch.softmax(torch.rand(batched_inputs[unfilled_inds].size()), dim=-1)
            batched_inputs[unfilled_inds] = random_assign.to(self.device)

        assert len(batched_inputs.shape) == 4
        batch_size = batched_inputs.shape[0]
        augment_factor = batched_inputs.shape[1]
        seq_len = batched_inputs.shape[2]
        emb_dim = batched_inputs.shape[3]
        # Generate predictions in a loop
        inputs_iter = batched_inputs.view(-1, seq_len, emb_dim)
        for iter_step in range(iters):
            batched_generator_preds_onehot, out_logits = self.model(inputs_iter, batched_constraint_graphs.view(-1, seq_len, seq_len), batched_var_inds.view(-1, seq_len), padding_mask=batched_padding_mask.view(-1, seq_len))
            inputs_iter = batched_generator_preds_onehot
        
        batched_generator_preds_onehot = batched_generator_preds_onehot.unsqueeze(1).view_as(batched_inputs)
        
        total_batch_loss = torch.tensor(0.0, device=self.device)

        # Iterate over sub-batches, represents augmented instance if dynamic problem, else equivalent to the whole batch
        # batched_X: shape static|dynamic = (1|B, B|A, seq_len, emb_dim)

        total_batch_loss += calculate_parallel_loss(batched_generator_preds_onehot, cpm_instances)        
        for idx, (var_inds, labels, generator_preds_onehot, padding_mask) in enumerate(zip(
            batched_var_inds, batched_labels, batched_generator_preds_onehot, batched_padding_mask
            )):
            # Loss and metrics computation

            # loss, batch_metrics = calculate_loss_and_accuracy(generator_preds_onehot, constraint_graphs, var_inds, labels=labels)
            # _loss, batch_metrics = calculate_loss_and_accuracy(generator_preds_onehot, cpm_instances[idx], var_inds, labels=labels)
            # TODO: when cleaning up, maybe change sequential_loss function to take the batched data and iterate inside, for coherence with parallel loss fx?
            #       but TBD if will be clean with calculate_accuracy fx
            _loss = calculate_sequential_loss(generator_preds_onehot, cpm_instances[idx])
            # TODO: check if this makes sense in this for loop, cuz seems like is always sequential anyways no matter the augmentation_factor situation
            #       ex. maybe we discover that the augmentation doesn't actually need to be squeezed/view()-ed all the time? or is necessary for iterating the for loop here?

            # tmpp.append(_loss.item())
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

                if test_loss < best_test_loss:
                    best_test_loss = test_loss
                    torch.save(self.model.state_dict(), os.path.join(self.model_save_path + f"_best"))

                    current_time = time.time() - training_start_time
                    print(f"Best model saved in {current_time} seconds at epoch {epoch}")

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

    # TODO: review if evaluate by iters and by time single instance are still useful (might do an equivalent for me, but would rework them)
    def evaluate_by_iters(self, loader, phase: str = 'test', iters=[1]):
        """
        Run the model on a batch of instances iteratively until a maximum iteration is reached.
        """
        self.model.eval()
        max_iters = max(iters)
        epoch_accuracy = {}
        time_elapsed = {}
        total_predictions = 0  # how many instances are there in total

        for iterations in iters:
            epoch_accuracy[iterations] = 0
            time_elapsed[iterations] = 0

        with torch.set_grad_enabled(False):

            for data_instance in loader:
                start_time = time.time()
                if self.has_labels:
                    inputs, labels, constraint_graphs, var_inds = data_instance
                    labels = labels.to(self.device)
                else:
                    inputs, constraint_graphs, var_inds = data_instance
                inputs = inputs.to(self.device)
                constraint_graphs = constraint_graphs.to(self.device)
                var_inds = var_inds.to(self.device)

                batch_size, seq_len, embedding_size = inputs.size()

                # if there are unfilled variables, initialize randomly
                unfilled_inds = self._get_var_indices(inputs)
                if torch.any(unfilled_inds):
                    random_assign = torch.softmax(torch.rand(inputs[unfilled_inds].size()), dim=-1)
                    inputs[unfilled_inds] = random_assign.to(self.device)

                solved_instances = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

                inputs_iter = inputs
                for iter_step in range(1, max_iters + 1):
                    # if self.visualize and self.csp_task.acc_fn.visualize:
                    #     self.csp_task.acc_fn.visualize(inputs_iter)

                    generator_preds_onehot, out_logits = self.model(inputs_iter, constraint_graphs, var_inds)
                    correct_instances = get_per_instance_accuracy(generator_preds_onehot)
                    solved_instances |= correct_instances
                    inputs_iter = generator_preds_onehot

                    if iter_step in iters:
                        end_time = time.time()
                        correct_instances_count = torch.sum(solved_instances)
                        epoch_accuracy[iter_step] += correct_instances_count.item()
                        time_elapsed[iter_step] += end_time - start_time

                total_predictions += batch_size

        for iterations in iters:
            epoch_accuracy[iterations] /= total_predictions

            print(f"{phase.capitalize()} {iterations} Iterations, Accuracy: {epoch_accuracy[iterations]:.4f}, Time Elapsed: {time_elapsed[iterations]}")

        return epoch_accuracy, time_elapsed

    def evaluate_by_time_single_instance(self, loader, phase: str = 'test', time_limits=[1]):
        """
        Run the model on a single instance iteratively until a time limit is reached.
        """

        is_train = False
        self.model.eval()

        max_iters = 100000

        epoch_accuracy = {}
        time_elapsed = {}
        iters_used = {}

        for timestamp in time_limits:
            epoch_accuracy[timestamp] = 0
            time_elapsed[timestamp] = 0
            iters_used[timestamp] = 0
        total_predictions = 0  # how many instances are there in total

        with torch.set_grad_enabled(is_train):
            for data_instance in loader:
                start_time = time.time()
                if self.has_labels:
                    inputs, labels, constraint_graphs, var_inds = data_instance
                    labels = labels.to(self.device)
                else:
                    inputs, constraint_graphs, var_inds = data_instance
                inputs = inputs.to(self.device)
                constraint_graphs = constraint_graphs.to(self.device)
                var_inds = var_inds.to(self.device)

                batch_size, var_seq_len, embed_size = inputs.size()

                # if there are unfilled variables, intialize randomly
                unfilled_inds = self._get_var_indices(inputs)
                if torch.any(unfilled_inds):
                    random_assign = torch.softmax(torch.rand(inputs[unfilled_inds].size()), dim=-1)
                    inputs[unfilled_inds] = random_assign.to(self.device)

                solved_instances = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
                inputs_iter = inputs
                curr_time_idx = 0
                for iter_step in range(1, max_iters+1):
                    generator_preds_onehot, out_logits = self.model(inputs_iter, constraint_graphs, var_inds)
                    inputs_iter = generator_preds_onehot
                    correct_instances = get_per_instance_accuracy(generator_preds_onehot, constraint_graphs, var_inds)
                    solved_instances |= correct_instances

                    time_spent = time.time() - start_time
                    if time_spent >= time_limits[curr_time_idx]:

                        time_elapsed[time_limits[curr_time_idx]] += time_spent
                        iters_used[time_limits[curr_time_idx]] += iter_step

                        # if any of the pool of candidates are solved, the instance is solved
                        if torch.any(solved_instances):
                            epoch_accuracy[time_limits[curr_time_idx]] += batch_size

                        else:
                            epoch_accuracy[time_limits[curr_time_idx]] += torch.sum(solved_instances).item()

                        curr_time_idx += 1
                        if curr_time_idx == len(time_limits):
                            break

                total_predictions += batch_size

        for timestamp in time_limits:
            epoch_accuracy[timestamp] /= total_predictions  # how many instances were completely correct

        return epoch_accuracy, time_elapsed, iters_used

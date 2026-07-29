import argparse
from torch import optim

# from cpmpy.solvers.consformer import CPM_consformer
from cpmpy.expressions.core import Expression

from .csptask import GenericTask

# from .csptask import SudokuTask
from .solvers import ConsFormer
from .criterion import *
from .trainer import Trainer
from .analysis import *

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

def parse_args():
    parser = argparse.ArgumentParser(description="parsing input arguments", prog='PROG', usage='%(prog)s [options]')

    parser.add_argument("--batch-size", type=int, default=512, required=False)
    parser.add_argument("--epochs", type=int, default=3000, required=False)
    parser.add_argument("--dropout", type=float, default=0.1, required=False)
    parser.add_argument("--data-range", type=str, default="76_80", required=False,
                        help="training set range of missing values from sudoku board")
    parser.add_argument("--loss", type=str, choices=["ABSE", "MSE", "DecomposedMSE"],
                        help="Penalty-based self-supervised loss for sudoku", default="MSE", required=False)
    parser.add_argument("--optimizer", type=str, choices=["RMSprop", "Adam", "AdamW"],
                        default="AdamW", required=False)
    parser.add_argument("--learning-rate", type=float, default=0.0001, required=False)
    parser.add_argument("--threshold", help="subset selection threshold",
                        #  0.7 means ~30% of variables will be included in the subset
                        type=float, default=0.7, required=False)
    parser.add_argument("--head-count", type=int, default=3, required=False)
    parser.add_argument("--layer-count", type=int, default=7, required=False)
    parser.add_argument("--hidden-size", type=int, default=128, required=False)
    parser.add_argument("--mixing-strategy", type=str, choices=["add", "no"], default="add", required=False)
    parser.add_argument("--ape-dim", type=int, default=2, choices=[0, 1, 2], required=False)
    parser.add_argument("--no-train", action="store_true",
                        help="if present, skip training and do analysis, assuming the model is already trained",
                        required=False)
    parser.add_argument("--rpe", type=str, choices=["learned", "mask", "no"], default="no",
                        help="if present use binary constrain graph as rpe for the attention", required=False)
    parser.add_argument("--no-gumbel", action="store_true",
                        help="if present, use softmax instead of gumbel-softmax for generating the solution")
    parser.add_argument("--tau", type=float, default=0.1, help="(gumbel)softmax temperature")

    return parser.parse_args()


def build_consformer(hyperparams: dict = {}, model_path: str = ""):
    model = ConsFormer(input_size=hyperparams["input_size"],
                    embedding_size=hyperparams["embedding_size"],
                    hidden_size=hyperparams["tf_hidden_size"],
                    output_size=hyperparams["output_size"],
                    num_heads=hyperparams["head_count"],
                    expand_size=hyperparams["expand_size"],
                    drop_out=hyperparams["dropout"],
                    num_layers=hyperparams["num_layers"],
                    vocab_size=hyperparams["vocab_size"],
                    subset_threshold=hyperparams["subset_threshold"],
                    ape_dim=hyperparams["ape_dim"],
                    mixing_strategy=hyperparams["mixing_strategy"],
                    rpe=hyperparams["rpe"],
                    tau=hyperparams["tau"],
                    no_gumbel=hyperparams["no_gumbel"],
                    )
    if model_path:
        try:
            model.load_state_dict(
                torch.load(model_path, map_location=device, weights_only=True))
            # print(f"Loading model: {model_path}")
        except RuntimeError as err:
            raise Exception("Model given to load does not match dimensions of problem (number of variables), or dimensions in hyperparameters.")
    
    return model



def get_arg_safe(args: dict, key: str, default, allowed = []):
    arg = args.get(key, default)

    if type(arg) != type(default):
        raise TypeError(f"Hyperparam given to consformer_trainer of invalid type," +\
                        f"expected {type(default)}, received {type(arg)}")        
    
    if allowed and arg not in allowed:
        raise ValueError(f"Hyperparam given to consformer_trainer not allowed," +\
                            f"choices: {allowed}, received value {arg}")        
    return arg

def get_hyperparameters(domain_size:int, args: dict):
    hyperparams = {}

    # Metadata for wandb logging:
    hyperparams["train_proportion"] = args.get("train_proportion", 0)
    hyperparams["val_proportion"] = args.get("val_proportion", 0)
    hyperparams["problem_name"] = args.get("problem_name", "")

    # model params for sudoku
    hyperparams["input_size"] = domain_size
    hyperparams["output_size"] = domain_size
    hyperparams["embedding_size"] = get_arg_safe(args, "hidden_size", 128)
    hyperparams["tf_hidden_size"] = get_arg_safe(args, "hidden_size", 128)
    hyperparams["expand_size"] = hyperparams["tf_hidden_size"]
    hyperparams["head_count"] = get_arg_safe(args, "head_count", 3)
    hyperparams["dropout"] = get_arg_safe(args, "dropout", 0.1)
    hyperparams["num_layers"] = get_arg_safe(args, "layer_count", 7)
    hyperparams["vocab_size"] = domain_size
    hyperparams["subset_threshold"] = get_arg_safe(args, "threshold", 0.7)
    hyperparams["mixing_strategy"] = get_arg_safe(args, "mixing_strategy", "add", allowed=["add", "no"])
    hyperparams["ape_dim"] = get_arg_safe(args, "ape_dim", 2, allowed=[0, 1, 2])
    hyperparams["rpe"] = get_arg_safe(args, "rpe", "no", allowed=["learned", "mask", "no"])
    hyperparams["no_gumbel"] = get_arg_safe(args, "no_gumbel", False)
    hyperparams["tau"] = get_arg_safe(args, "tau", 0.1)

    # training params
    hyperparams["num_epochs"] = get_arg_safe(args, "epochs", 3000)
    hyperparams["learning_rate"] = get_arg_safe(args, "learning_rate", 0.0001)
    hyperparams["loss_function_name"] = get_arg_safe(args, "loss", "MSE", allowed=["ABSE", "MSE", "DecomposedMSE"])
    hyperparams["optimizer_name"] = get_arg_safe(args, "optimizer", "AdamW", allowed=["RMSprop", "Adam", "AdamW"])
    hyperparams["batch_size"] = get_arg_safe(args, "batch_size", 512)
    hyperparams["scheduler"] = get_arg_safe(args, "scheduler", "", allowed=["", "ExponentialLR", "CosineAnnealingLR"])

    return hyperparams

def build_trainer(domain_size: int, train_loader, test_loader, args: dict = {}, model_save_path:str = "", 
                  solver=None, has_labels=False, train_log: bool = False):
    # TODO: have a dynamic problem naming system

    # if torch.cuda.is_available():
    #     device = torch.device("cuda")
    # else:
    #     device = torch.device("cpu")
    if solver is None:
        raise Exception("Solver must be given to train function.")

    problem_name = "test"
    params = get_hyperparameters(domain_size, args)
    
    model_name = f"generic-consformer-{problem_name}-epochs{params['num_epochs']}-{params['rpe']}rpe-{params['subset_threshold']}-{params['ape_dim']}dape-{params['mixing_strategy']}mixer-{params['loss_function_name']}-{'softmax' if params['no_gumbel'] else 'gumbel'}{params['tau']}-{params['optimizer_name']}-dropout{params['dropout']}-embed{params['embedding_size']}-{params['head_count']}h{params['num_layers']}l-bs{params['batch_size']}-lr{params['learning_rate']}"

    # TODO: bring back ability to choose loss formula type, if needed
    # loss_functions = {"ABSE": CustomGenericLossABSE,
    #                 "MSE": CustomGenericLossMSE,
    #                 "DecomposedMSE": CustomGenericLossDecomposedMSE,
    #                 }
    # loss_func = loss_functions[params["loss_function_name"]]()

    # TODO: add logic to determin if has_labels, depending on input to build_trainer()
    acc_func = CustomGenericAccuracy(solver)
    loss_func = CustomGenericLoss(solver.constraints)
    sudoku_task = GenericTask(loss_func, acc_func, has_labels=has_labels)

    optimizer_funcs = {"AdamW": optim.AdamW,
                    "RMSprop": optim.RMSprop,
                    "Adam": optim.Adam,
                    }

    model = build_consformer(params)

    optimizer = optimizer_funcs[params["optimizer_name"]](model.parameters(), lr=params["learning_rate"])

    if params["scheduler"] == "":
        scheduler = None
    elif params["scheduler"] == "ExponentialLR":
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.90)  # Exponential decay of learning rate
    elif params["scheduler"] == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params["num_epochs"], eta_min=0.00001)
    else:
        raise Exception(f"Scheduler '{params["scheduler"]}' is not available.")

    trainer = Trainer(
        model=model,
        csp_task=sudoku_task,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
        num_epochs=params["num_epochs"],
        optimizer=optimizer,
        scheduler=scheduler,
        learning_rate=params["learning_rate"],
        log_interval=10,
        model_name=model_name,
        visualize=False,
        model_save_path=model_save_path,
        hyperparams=params,
        train_log=train_log,
    )

    # run_analysis_easy_sudoku(trainer, device, test_iters=[20, 200, (2000-1600)], datasets=[data_range, f"{data_range}_OOD"])
    return trainer


if __name__ == '__main__':
    torch.manual_seed(0xdeadbeef)
    # build_consformer(9)
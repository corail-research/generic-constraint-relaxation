import argparse
from torch import optim

from .solvers import ConsFormer
from .criterion import *
from .trainer import Trainer
from ..instance import CPM_instance

from ..constants import *

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

def build_consformer(hyperparams: dict = {}, model_path: str = ""):
    model = ConsFormer(input_size=hyperparams["input_size"],
                    embedding_size=hyperparams["embedding_size"],
                    hidden_size=hyperparams["tf_hidden_size"],
                    output_size=hyperparams["output_size"],
                    num_heads=hyperparams["head_count"],
                    expand_size=hyperparams["expand_size"],
                    drop_out=hyperparams["dropout"],
                    num_layers=hyperparams["layer_count"],
                    vocab_size=hyperparams["vocab_size"],
                    subset_threshold=hyperparams["subset_threshold"],
                    ape_dim=hyperparams["ape_dim"],
                    mixing_strategy=hyperparams["mixing_strategy"],
                    rpe=hyperparams["rpe"],
                    tau=hyperparams["tau"],
                    no_gumbel=hyperparams["no_gumbel"],
                    domain_encoding=hyperparams["domain_encoding"],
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
    # TODO: have seperate file / specification of all hyperparams 
    # (and by which solver they are used, ex consformer vs generic loss search) 
    # AND specify default avlues in that same file for ease of modification/checking
    # MAYBE even class? at least something to make sure that all required params are recognized / defaulted if absent..
    hyperparams = {}

    # Metadata for wandb logging:
    hyperparams["train_proportion"] = args.get("train_proportion", 0)
    hyperparams["val_proportion"] = args.get("val_proportion", 0)
    hyperparams["problem_name"] = args.get("problem_name", "")

    # model params for consformer
    hyperparams["input_size"] = domain_size
    hyperparams["output_size"] = domain_size
    hyperparams["embedding_size"] = get_arg_safe(args, "hidden_size", 128)
    hyperparams["tf_hidden_size"] = get_arg_safe(args, "hidden_size", 128)
    hyperparams["expand_size"] = hyperparams["tf_hidden_size"]
    hyperparams["head_count"] = get_arg_safe(args, "head_count", 3)
    hyperparams["dropout"] = get_arg_safe(args, "dropout", 0.1)
    hyperparams["layer_count"] = get_arg_safe(args, "layer_count", 7)
    hyperparams["vocab_size"] = domain_size
    hyperparams["subset_threshold"] = get_arg_safe(args, "subset_threshold", 0.7)
    hyperparams["mixing_strategy"] = get_arg_safe(args, "mixing_strategy", "add", allowed=["add", "no"])
    hyperparams["ape_dim"] = get_arg_safe(args, "ape_dim", 2, allowed=[0, 1, 2])
    hyperparams["rpe"] = get_arg_safe(args, "rpe", "no", allowed=["learned", "mask", "no"])
    hyperparams["no_gumbel"] = get_arg_safe(args, "no_gumbel", False)
    hyperparams["tau"] = get_arg_safe(args, "tau", 0.1)
    hyperparams["domain_encoding"] = get_arg_safe(args, "domain_encoding", "no", allowed=["basic", "no"])
    hyperparams["loss_dim"] = get_arg_safe(args, "loss_dim", 1, allowed=[0, 1, 2])
    # Synthetic variables (and <, <=, >, >=, and, or, ->): False: probabilistic (weighted model counting, product), True: t-norm of loss_dim
    hyperparams["use_nested_loss_dim"] = get_arg_safe(args, "use_nested_loss_dim", False)
    hyperparams['quad_regularizer_coef'] = get_arg_safe(args, "quad_regularizer_coef", 0.0)
    hyperparams['lin_regularizer_coef'] = get_arg_safe(args, "lin_regularizer_coef", 0.0)
    # Loss of every top-level binary constraint (==, !=, <, ..., and, or, ->): True: -log P(constraint holds), False: 1 - P(holds).
    # The log keeps a gradient on saturated (confident) wrong outputs, where 1 - P(holds) has almost none (see the nonogram
    # investigation). The globals (alldifferent, gcc) keep their dedicated losses. All loss values (training, validation, printed
    # final losses) are then on the log scale; the solved check is unchanged (the log loss is 0 iff the constraint holds).
    hyperparams["log_loss"] = get_arg_safe(args, "log_loss", False)
    # Random initial assignment of the free variables (training and solving): True: one-hot, a uniformly random value of each
    # domain, so that the variables left unchanged by the subset improvement hold, for the loss, the value the network sees;
    # False: near-uniform softmax(rand) distributions, as in the original ConsFormer (for comparisons).
    hyperparams["hard_random_init"] = get_arg_safe(args, "hard_random_init", False)

    # training params
    hyperparams["num_epochs"] = get_arg_safe(args, "epochs", 3000)
    hyperparams["learning_rate"] = get_arg_safe(args, "learning_rate", 0.0001)
    hyperparams["loss_function_name"] = get_arg_safe(args, "loss", "MSE", allowed=["ABSE", "MSE", "DecomposedMSE"])
    hyperparams["optimizer_name"] = get_arg_safe(args, "optimizer", "AdamW", allowed=["RMSprop", "Adam", "AdamW"])
    hyperparams["batch_size"] = get_arg_safe(args, "batch_size", 512)
    hyperparams["scheduler"] = get_arg_safe(args, "scheduler", "", allowed=["", "ExponentialLR", "CosineAnnealingLR"])

    # others
    hyperparams["synthetic_dataset_size"] = get_arg_safe(args, "synthetic_dataset_size", 1024)
    hyperparams["assignment_augment_factor"] = get_arg_safe(args, "assignment_augment_factor", 1) 
    # Value of 1 means no augmentation, because it is multiplicative
    # Should be a strictly positive integer, might need to add a checker function for hyperparameters?

    return hyperparams

SHORT_HYPERPARAM_NAMES = {
    "train_proportion": "t_prop",
    "val_proportion": "v_prop",
    "problem_name": "pb",
    "test_problem_name": "test_pb",
    "input_size": "isz",
    "output_size": "osz",
    "embedding_size": "emsz",
    "expand_size": "exsz",
    "tf_hidden_size": "tf_hsz",
    "head_count": "hds",
    "dropout": "drp",
    "layer_count": "lay",
    "vocab_size": "voc_sz",
    "subset_threshold": "subs",
    "mixing_strategy": "mix",
    "ape_dim": "ape",
    "rpe": "rpe",
    "no_gumbel": "no_gmb",
    "tau": "tau",
    "domain_encoding": "dom_enc",
    "num_epochs": "ep",
    "learning_rate": "lr",
    "loss_function_name": "loss",
    "optimizer_name": "opti",
    "batch_size": "bs",
    "scheduler": "sch",
    "synthetic_dataset_size": "synth_sz",
    "assignment_augment_factor": "augmt",
    "loss_dim": "ld",
    "use_nested_loss_dim": "nld",
    "quad_regularizer_coef": "qreg",
    "lin_regularizer_coef": "lreg",
    "log_loss": "logl",
    "hard_random_init": "hrinit",
}

def get_model_name(params = {}, problem_name = ""):
    name = "gen-cons_" + problem_name
    for key in sorted(params):
        if key == "problem_name" or key == "test_problem_name": # Params to skip
            continue
        shortened_key = SHORT_HYPERPARAM_NAMES.get(key, key)
        name = name + '_' + str(shortened_key) + '-' + str(params[key])
    return name

def build_trainer(domain_size: int, train_loader, test_loader, args: dict = {}, model_save_path:str = "", 
                # #TODO: also find out if models is useful, now that we have instances which have constraint list
                #   solver=None, has_labels=False, train_log: bool = False, cpm_models: list[Model]=[], cpm_instances: list=[]):
                    has_labels=False, train_log: bool = False, 
                    train_cpm_instances: list[CPM_instance]=[], test_cpm_instances: list[CPM_instance]=[]): 

    params = get_hyperparameters(domain_size, args)
    model_name = get_model_name(params, params["problem_name"])

    # TODO: bring back ability to choose loss formula type, if needed
    # loss_functions = {"ABSE": CustomGenericLossABSE,
    #                 "MSE": CustomGenericLossMSE,
    #                 "DecomposedMSE": CustomGenericLossDecomposedMSE,
    #                 }
    # loss_func = loss_functions[params["loss_function_name"]]()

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
        raise Exception(f"Scheduler '{params['scheduler']}' is not available.")

    trainer = Trainer(
        model=model,
        device=device,
        train_loader=train_loader,
        has_labels=has_labels,
        test_loader=test_loader,
        num_epochs=params["num_epochs"],
        optimizer=optimizer,
        scheduler=scheduler,
        learning_rate=params["learning_rate"],
        log_interval=VALIDATION_BATCH_INTERVAL,
        acc_in_train=ACCURACY_IN_TRAIN,
        model_name=model_name,
        visualize=VISUALIZE_INSTANCE,
        model_save_path=model_save_path,
        hyperparams=params,
        train_log=train_log,
        train_cpm_instances=train_cpm_instances,
        test_cpm_instances=test_cpm_instances,
    )

    return trainer


if __name__ == '__main__':
    torch.manual_seed(0xdeadbeef)
    # build_consformer(9)
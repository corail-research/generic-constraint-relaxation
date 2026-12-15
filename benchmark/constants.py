########### WHAT TO RUN ##################
# None: all the problems of cases.PROBLEMS, else a list of their names
# CASES = [
#     # "AllDifferent (dedicated)",
#     # "AllDifferent, != primitives (dedicated)",
#     "AllDifferent (decomposed)",
#     # "AllDifferent, more values (dedicated)",
#     "AllDifferent, more values (decomposed)",
#     # "AllDifferentExceptN",
#     "AllDifferentExcept0",
#     "AllEqual",
#     # "AllEqualExceptN",
# ]
CASES = None
LOSS_DIMS = [0, 1, 2]
NESTED = True                   # use_nested_loss_dim
RUN_OVERFIT = False              # part B (part A always runs)
PROTOCOLS = ["no_hint", "hint"] # part B: no variable / N_HINTS variables pre-assigned in each instance
RUN_CONTROL = True              # part B, hint protocol: also train a network on the primitives only
SEED = 0

########### PART A (validation of the losses) ##################
N_PER_GROUP = 64                # predictions per group (solutions, near-solutions, ...)
N_SEQUENTIAL = 8                # predictions per group also computed by the sequential reference (slow)
SEQ_TOL = 1e-9                  # max difference allowed between the parallel and sequential losses
MAX_COUNT = 1_000_000           # solutions counted by ortools (beyond: the count is a lower bound)
MAX_SOLUTIONS = 20_000          # solutions kept
COUNT_TIME_LIMIT = 120.0        # seconds, per count
CONFIDENCE = 0.8                # fractional predictions: CONFIDENCE * one-hot + (1 - CONFIDENCE) * uniform over the domain

# Targets of a problem (see cases.py): the missed ones are marked in the table
MAX_DENSITY = 0.01
MAX_SHARE = 0.10
MIN_SOLUTIONS = 10

########### PART B (overfitting test) ##################
N_TRAIN = 2048
N_TEST = 100
N_HINTS = 2
TRAIN_SHARE = 0.8               # share of the solutions used for training, the others are for the test
MAX_ITERS = 50                  # iterations of the network per instance
ORTOOLS_TIME_LIMIT = 10.0       # seconds, per instance
HYPERPARAMS = {"batch_size": 512, "assignment_augment_factor": 1, "epochs": 150, "learning_rate": 0.0005, "rpe": "mask", "ape_dim": 1,
               "layer_count": 3, "hidden_size": 126, "head_count": 3, "subset_threshold": 0.5}

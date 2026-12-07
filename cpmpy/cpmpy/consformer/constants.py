########### GLOBAL CONTROL ##################
TRAIN = True
EVAL = True
SOLVE_CP = False # NOTE: cannot run on DRAC cloud


########### TRAINING ##################
# Training and validation settings
VALIDATION_BATCH_INTERVAL = 10
ACCURACY_IN_TRAIN = False
# Random initial assignment of the free variables (training and solving): True: one-hot, a uniformly random value of each
# domain, so that the variables left unchanged by the subset improvement hold, for the loss, the value the network sees;
# False: near-uniform softmax(rand) distributions, as in the original ConsFormer (for comparisons).
HARD_RANDOM_INIT = True

# Wandb logging toggles
TRAIN_LOG = False
VALIDATION_LOG = False
VALIDATION_PER_ITER_LOG = False # Requires VALIDATION_LOG be set first


########### VISUALIZATIONS (experiental) #################
VISUALIZE_INSTANCE=False
VISU_ATTN = False

########### VALIDATION AND SOLVING #################
USE_BEST_MODEL = False # else use final one saved
# TEST_MAX_ITERS = 2300
TEST_MAX_ITERS = 200#0
TEST_BATCH_SIZE = 1#024 # instances solved at once (one forward pass per iteration for the batch, see CPM_consformer.solve_batch); 1 = one at a time
BREAK_UPON_SOLVE = True # break the validation iter upon first solution found, else continue to max_iters to log full trajectory/convergence
                        # NOTE: requires checking accuracy every iteration, therefore could be slower for complex problems
SOLVED_CHECK_BY_LOSS = False # solved = zero loss of the argmax assignment (all constraints in parallel, on the GPU), else cpmpy's get_accuracy;
                             # experimental, see LIMITATIONS.md for constraints with a positive loss on valid solutions
TEST_MAX_INSTANCE_COUNT = 5#_000
PRINT_FINAL_EVAL_METRICS = True # print partial accuracy + loss of the argmax-ed final prediction (loss_dim 0/1/2, nested=True) at the end of each solve


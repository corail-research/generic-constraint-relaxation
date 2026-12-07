########### GLOBAL CONTROL ##################
TRAIN = True
EVAL = True
SOLVE_CP = False # NOTE: cannot run on DRAC cloud


########### TRAINING ##################
# Training and validation settings
VALIDATION_BATCH_INTERVAL = 10
ACCURACY_IN_TRAIN = False
# Separator tokens (as [SEP] in NLP, experimental, for nonogram-sep): a variable whose name contains SEP_MARKERS[k] gets the
# learned embedding k (in place of its value's embedding), carried by an extra column of the domain features. Meant for
# rpe "learned" or "no" (the separators, fixed with ==, have no constraint graph edge). False: unchanged model.
SEP_TOKENS = False
SEP_MARKERS = ("[SEP]", "[ISEP]")  # between-variables separator, inner separator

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


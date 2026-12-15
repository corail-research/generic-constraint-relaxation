"""
Internal settings of training and solving. They are not hyperparameters of the method (those are in the run scripts' presets,
see model/consformer.py, get_hyperparameters), and the paper's experiments use these values.
"""

########### TRAINING ##################
VALIDATION_BATCH_INTERVAL = 10  # validation every VALIDATION_BATCH_INTERVAL epochs (and at the first and last ones)
ACCURACY_IN_TRAIN = False       # also compute the accuracies of the training batches (slower), else only in validation


########### VALIDATION AND SOLVING #################
USE_BEST_MODEL = True # else use final one saved
TEST_BATCH_SIZE = 512 # instances solved at once (one forward pass per iteration for the batch, see CPM_consformer.solve_batch); 1 = one at a time
BREAK_UPON_SOLVE = True # break the validation iter upon first solution found, else continue to max_iters to log full trajectory/convergence
                        # NOTE: requires checking accuracy every iteration, therefore could be slower for complex problems
SOLVED_CHECK_BY_LOSS = True # solved = zero loss of the argmax assignment (all constraints in parallel, on the GPU), else cpmpy's get_accuracy;
                             # see docs/LIMITATIONS.md for constraints with a positive loss on valid solutions
PRINT_FINAL_EVAL_METRICS = True # print partial accuracy + loss of the argmax-ed final prediction (loss_dim 0/1/2, nested=True) at the end of each solve

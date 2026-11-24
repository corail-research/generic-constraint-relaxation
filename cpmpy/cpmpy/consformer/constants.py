# Training and evaluation runs toggle
TRAIN = True
EVAL = True
SOLVE_CP = False # NOTE: cannot run on DRAC cloud

# Training and validation settings
VALIDATION_BATCH_INTERVAL = 10
ACCURACY_IN_TRAIN = False

# TODO: mb eventually fetch these constants directly from here as training options,
#       instead of taking it in main and passing it down to trainer fx by fx

# Wandb logging toggles
TRAIN_LOG = False
VALIDATION_LOG = False
VALIDATION_PER_ITER_LOG = False # Requires VALIDATION_LOG be set first

# Visualizations
VISUALIZE_INSTANCE=False
VISU_ATTN = False

# Model testing
USE_BEST_MODEL = True # else use final one saved
TEST_MAX_ITERS = 200
BREAK_UPON_SOLVE = True # break the validation iter upon first solution found, else continue to max_iters to log full trajectory/convergence
                        # NOTE: requires checking accuracy every iteration, therefore could be slower for complex problems
TEST_MAX_INSTANCE_COUNT = 20
PRINT_FINAL_EVAL_METRICS = True # print partial accuracy + loss of the argmax-ed final prediction (loss_dim 0/1/2, nested=True) at the end of each solve


# ... solved?? probably cuz cons list is empty so accuracy is 1 by default or smthng??

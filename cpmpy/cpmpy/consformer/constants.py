# Training and evaluation runs toggle
TRAIN = True
EVAL = False

# Training and validation settings
VALIDATION_BATCH_INTERVAL = 10
ACCURACY_IN_TRAIN = False

# Wandb logging toggles
TRAIN_LOG = False
VALIDATION_LOG = False
VALIDATION_PER_INSTANCE_LOG = False # Requires VALIDATION_LOG be set first

# Visualizations
VISUALIZE_INSTANCE=False
VISU_ATTN = False

# Model testing
USE_BEST_MODEL = False # else use final one saved
TEST_MAX_ITERS = 10
BREAK_UPON_SOLVE = True # break the validation iter upon first solution found, else continue to max_iters to log full trajectory/convergence
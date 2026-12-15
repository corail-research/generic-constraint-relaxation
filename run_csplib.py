"""
CSPLib problems and puzzles (paper, Experiment 2), see examples/__init__.py.
    social-golfers, magic-sequence, all-interval   a single model: trains on it, then solves it from 500 random starts
    nonogram, minesweeper                          random puzzles: trains on 4,096, then solves 500 others
Validation (val_proportion in main, see val_set there): the network of the best validation loss is kept, on a copy of
the single model (only with val_proportion=1.0), or on the first val_proportion of the test puzzles. Without validation
(val_proportion=0.0, as in the runs of the paper), the network of the last epoch is kept.

    python run_csplib.py --problem magic-sequence --size 4
    python run_csplib.py --problem social-golfers --size 3-3-3      # weeks-groups-size
    python run_csplib.py --problem nonogram --size 5 --relaxation lukasiewicz
    python run_csplib.py --problem minesweeper --size 6 --cpsat     # CP-SAT reference

Sizes of the paper: social-golfers 3-3-3, magic-sequence 4 and 7, all-interval 3 and 4, nonogram 3 to 5,
minesweeper 4 to 6.
"""
import copy
from examples import CSPLIB_PROBLEMS
from generic_consformer import cli

GRIDS = {"nonogram", "minesweeper"}  # puzzles with data: many models; the others are a single model
# None: depends on --problem, see main
PRESET = dict(relaxation="product", loss="nll", init="soft", layers=4, heads=3, hidden_size=128, dropout=0.1,
              epochs=None, lr=1e-4, batch_size=None, subset_threshold=0.5, max_iters=2_000, results_dir="results/csplib")


def main():
    notes = {"epochs": "default: 4000 for nonogram and minesweeper, 2000 for the others",
             "batch_size": "default: 512 for nonogram and minesweeper, 1 for the others (a single model)"}
    parser = cli.make_parser(__doc__, PRESET, list(cli.RELAXATIONS), notes)
    parser.add_argument("--problem", choices=sorted(CSPLIB_PROBLEMS), required=True)
    parser.add_argument("--size", required=True, help="size of the instance (social-golfers: weeks-groups-size, e.g. 3-3-3)")
    args = parser.parse_args()
    grid = args.problem in GRIDS
    args.epochs = (4_000 if grid else 2_000) if args.epochs is None else args.epochs
    args.batch_size = (512 if grid else 1) if args.batch_size is None else args.batch_size

    try:
        size = tuple(int(s) for s in args.size.split("-")) if args.problem == "social-golfers" else int(args.size)
    except ValueError:
        parser.error(f"invalid --size {args.size}")
    if args.problem == "social-golfers":
        if len(size) != 3:
            parser.error("social-golfers: --size weeks-groups-size, e.g. 3-3-3")
        name = "sgolf_{}-{}-{}".format(*size)
    else:
        name = f"{args.problem}-{size}"

    hp = cli.hyperparameters(args, loss_dim=cli.RELAXATIONS[args.relaxation], use_nested_loss_dim=True)
    hp |= dict(rpe="mask" if args.problem == "all-interval" else "learned", ape_dim=1,
               domain_encoding="basic" if grid else "no",  # basic: the network sees the domain of each variable
               # A single model: each epoch trains on 512 random starts of it
               assignment_augment_factor=1 if grid else 512, synthetic_dataset_size=1,
               train_proportion=1.0, val_proportion=1.0,  # validation: val_set below (a single model: 1.0, else none)
               problem_name=name, test_problem_name=name)

    cli.setup(args)
    models, test_models = CSPLIB_PROBLEMS[args.problem](size)
    # Validation set, given to cli.run as an external set (train_proportion=1.0, the whole training set is trained on):
    # copies of the models, so that training never shares a model with the test set. The trainer keeps its first
    # int(val_proportion * size) instances (see CPM_consformer.train), size being, for a single model, synthetic_dataset_size
    # (1): its validation needs val_proportion=1.0, any lower value gives an empty set (no validation).
    val_set = None
    if cli.needs_training_set(args):
        val_models = copy.deepcopy(test_models) if grid else [copy.deepcopy(models[0])]
        val_set = (val_models, None, None, None)
    cli.run(args, hp, (models, None, None, None), (test_models, None, None), val_set)


if __name__ == "__main__":
    main()

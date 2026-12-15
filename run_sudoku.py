"""
Sudoku 9x9 (paper, Experiment 1): trains on the 39-50 givens boards of the original ConsFormer, keeps the network of the
best validation loss on the 39-50 test boards, then solves the 39-50 test boards (--test id, in distribution, the
default) or the 47-64 ones (--test ood, out of distribution).

    python run_sudoku.py --relaxation product              # decomposed AllDifferent (pairwise !=), product t-norm
    python run_sudoku.py --relaxation dedicated            # dedicated relaxation of AllDifferent (original ConsFormer)
    python run_sudoku.py --relaxation product --cpsat      # CP-SAT reference

The datasets are not included, see README.md (Data).
"""
from examples.sudoku import build_sudoku_N, build_sudoku_N_neq, load_boards
from generic_consformer import cli

PRESET = dict(relaxation="product", loss="standard", init="soft", layers=7, heads=3, hidden_size=128, dropout=0.1,
              epochs=5_000, lr=1e-4, batch_size=512, subset_threshold=0.5, max_iters=2_000, results_dir="results/sudoku")

DATA_RANGE = {"id": "39_50", "ood": "47_64"}


def main():
    parser = cli.make_parser(__doc__, PRESET, ["dedicated", *cli.RELAXATIONS])
    parser.add_argument("--test", choices=["id", "ood"], default="id",
                        help="test boards: id, 39-50 givens, as the training ones, or ood, 47-64 givens (default: id)")
    args = parser.parse_args()
    if args.relaxation == "dedicated" and args.loss == "nll":
        parser.error("--loss nll applies to the decomposed relaxations only (not to the dedicated one)")

    if args.relaxation == "dedicated":
        build, name = build_sudoku_N, "sudoku"
        hp = cli.hyperparameters(args, loss_dim=1, use_nested_loss_dim=False)
    else:
        build, name = build_sudoku_N_neq, "sudoku-neq"
        hp = cli.hyperparameters(args, loss_dim=cli.RELAXATIONS[args.relaxation], use_nested_loss_dim=True)
    test_name = f"sudoku-ood_3x3_{DATA_RANGE['ood']}" if args.test == "ood" else f"sudoku_3x3_{DATA_RANGE['id']}"
    hp |= dict(assignment_augment_factor=1, rpe="no", ape_dim=2, synthetic_dataset_size=1,
               train_proportion=1.0, val_proportion=1.0,  # validation: all the boards of val_set below
               problem_name=f"{name}_3x3_{DATA_RANGE['id']}", test_problem_name=test_name)

    cli.setup(args)

    def boards(split, data_range):
        """Boards (0: empty cell), their solutions, and the mask of the cells to fill."""
        x = load_boards(cli.data_file(args, "sudoku", f"sudoku_{data_range}_{split}.pt"))
        y = load_boards(cli.data_file(args, "sudoku", f"labels_{data_range}_{split}.pt"))
        return x, y, x == 0

    # One model for every board: the given cells are set from the data. Training, validation and test on the same model
    # (AllDifferent for the dedicated relaxation, pairwise != for the others).
    train_set = val_set = None
    if cli.needs_training_set(args):
        x, y, mask = boards("train", DATA_RANGE["id"])
        train_set = ([build()], x, y, mask)
        x, y, mask = boards("test", DATA_RANGE["id"])
        val_set = ([build()], x, y, mask)
    x, _, mask = boards("test", DATA_RANGE[args.test])
    cli.run(args, hp, train_set, ([build()], x, mask), val_set)


if __name__ == "__main__":
    main()

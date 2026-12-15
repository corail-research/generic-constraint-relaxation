"""
Template: the method on your own CSP. Fill in build_models() and load_data() (the TODOs), adjust PRESET and PROBLEM_NAME,
then run:
    python template.py                 # trains, then solves the test instances (see python template.py --help)
    python template.py --cpsat         # CP-SAT reference

The constraints the method supports (as of cpmpy 1.1.1, see README.md and docs/LIMITATIONS.md):
    primitives      ==, !=, <, <=, >, >=, ->, not, and / or of two operands, sums (x + y + 1), c * x
    globals        AllDifferent, AllDifferentExcept0, AllDifferentExceptN, AllEqual, Count, Among,
                    GlobalCardinalityCount, Increasing, IncreasingStrict, Decreasing, DecreasingStrict,
                    Cumulative (one demand for all tasks), NoOverlap, NoOverlapOptional, Element, Inverse, Circuit,
                    IfThenElse, Xor, InDomain
Element, Inverse and Circuit are supported when the number of variables equals the size of their domain. Not supported:
x * y, x % c, x // c, abs, min, max, sums with several coefficients (2*x + 3*y), clauses of 3+ literals (a | b | c).
See examples/ for complete problems (examples/__init__.py for those of Experiment 2).
"""
from generic_consformer import cli

PROBLEM_NAME = "my-problem"  # in the name of the saved network and of its logs
PRESET = dict(relaxation="product", loss="nll", init="soft", layers=4, heads=3, hidden_size=128, dropout=0.1,
              epochs=1_000, lr=1e-4, batch_size=512, subset_threshold=0.5, max_iters=1_000,
              results_dir="results/template")


def build_models():
    """
    The cpmpy models of the problem, as (train models, test models). Either:
      - one model per instance (as graph coloring or nonogram): lists of models, and load_data() returns None;
      - a single model, whose instances are given by data (as sudoku): [model], [model], and load_data() gives the data;
      - a single model without data (as magic sequence): [model], and the test models are copies of it, each solved
        from its own random start. Set assignment_augment_factor in main to train on that many random starts per epoch.
    """
    raise NotImplementedError("TODO: build the cpmpy models of your problem (see examples/)")


def load_data():
    """
    None if the instances are given by their models only. Else (train_data, train_labels, test_data): integer tensors of
    shape (n_instances, n_variables), one column per variable of the model in natural order of their names
    (natsort), 0 for a free variable (to predict), the value of the variable otherwise. train_labels: the solutions (or
    None); they are only used for the accuracy of the logs, the training is self-supervised.
    """
    raise NotImplementedError("TODO: return None, or load the data of your instances (see run_sudoku.py)")


def main():
    parser = cli.make_parser(__doc__, PRESET, list(cli.RELAXATIONS))
    args = parser.parse_args()
    hp = cli.hyperparameters(args, loss_dim=cli.RELAXATIONS[args.relaxation], use_nested_loss_dim=True)
    hp |= dict(rpe="learned", ape_dim=1, assignment_augment_factor=1, synthetic_dataset_size=1,
               domain_encoding="no",  # "basic": the network sees the domain of each variable (variables of different domains)
               # No validation: the network of the last epoch is kept. For validation instances, set val_proportion=1.0
               # and give val_set to cli.run, as (models, data, labels, mask), see run_sudoku.py.
               train_proportion=1.0, val_proportion=0.0,
               problem_name=PROBLEM_NAME, test_problem_name=PROBLEM_NAME)

    cli.setup(args)
    models, test_models = build_models()
    data = load_data()
    if data is None:
        train_set, test_set = (models, None, None, None), (test_models, None, None)
    else:
        train_data, train_labels, test_data = data
        train_set = (models, train_data, train_labels, train_data == 0)
        test_set = (test_models, test_data, test_data == 0)
    cli.run(args, hp, train_set, test_set)


if __name__ == "__main__":
    main()

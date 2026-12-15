"""
Graph coloring (paper, Experiment 1), on the graphs of the original ConsFormer: one model per graph, a != per edge.
    --colors 5   trains on the 50-vertex graphs, validation on their test set, OOD test on the 100-vertex graphs
    --colors 10  trains on the 100-vertex graphs, validation on their test set, OOD test on the 200-vertex graphs
The network of the best validation loss is kept. It then solves the validation graphs (--test id, in distribution, the
default) or the larger graphs (--test ood, out of distribution).

    python run_graph_coloring.py --colors 5
    python run_graph_coloring.py --colors 10 --relaxation lukasiewicz
    python run_graph_coloring.py --colors 5 --cpsat         # CP-SAT reference

The datasets are not included, see README.md (Data).
"""
from examples.graph_coloring import build_gcol, load_adj_matrices
from generic_consformer import cli

# None: depends on --colors, see BY_COLORS
PRESET = dict(relaxation="product", loss="standard", init="hard", layers=None, heads=3, hidden_size=128, dropout=0.1,
              epochs=5_000, lr=1e-4, batch_size=512, subset_threshold=0.7, max_iters=None,
              results_dir="results/graph_coloring")
# colors: vertices of the training (and validation) graphs, of the OOD test graphs, layers, max_iters
BY_COLORS = {5: dict(vertices=50, ood_vertices=100, layers=4, max_iters=2_300),
             10: dict(vertices=100, ood_vertices=200, layers=7, max_iters=1_450)}


def main():
    notes = {"layers": "default: 4 with 5 colors, 7 with 10", "max_iters": "default: 2300 with 5 colors, 1450 with 10"}
    parser = cli.make_parser(__doc__, PRESET, list(cli.RELAXATIONS), notes)
    parser.add_argument("--colors", type=int, choices=sorted(BY_COLORS), required=True, help="number of colors")
    parser.add_argument("--test", choices=["id", "ood"], default="id",
                        help="test graphs: id, the size of the training ones, or ood, the larger ones (default: id)")
    args = parser.parse_args()
    k, cfg = args.colors, BY_COLORS[args.colors]
    args.layers = cfg["layers"] if args.layers is None else args.layers
    args.max_iters = cfg["max_iters"] if args.max_iters is None else args.max_iters

    test_vertices = cfg["ood_vertices"] if args.test == "ood" else cfg["vertices"]
    hp = cli.hyperparameters(args, loss_dim=cli.RELAXATIONS[args.relaxation], use_nested_loss_dim=True)
    hp |= dict(assignment_augment_factor=1, rpe="mask", ape_dim=1, synthetic_dataset_size=1,
               train_proportion=1.0, val_proportion=1.0,  # validation: all the graphs of val_set below
               problem_name=f"gcol_{cfg['vertices']}_{k}", test_problem_name=f"gcol_{test_vertices}_{k}")

    cli.setup(args)

    def graphs(vertices, split):
        return build_gcol(load_adj_matrices(cli.data_file(args, "graph_coloring",
                                                          f"graphcoloring_{vertices}_vert_{k}_color_{split}.pt")), k)

    train_set = val_set = None
    if cli.needs_training_set(args):
        train_set = (graphs(cfg["vertices"], "train"), None, None, None)
        val_set = (graphs(cfg["vertices"], "test"), None, None, None)
    cli.run(args, hp, train_set, (graphs(test_vertices, "test"), None, None), val_set)


if __name__ == "__main__":
    main()

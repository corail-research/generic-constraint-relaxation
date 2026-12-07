"""
Minesweeper problem in CpMPy

Based on the Minesweeper model of Hakan Kjellerstrand
http://www.hakank.org/common_cp_models/#minesweeper

A specification is a square matrix of characters. Alphanumeric
characters represent the number of mines adjacent to that field.
X represent fields with an unknown number of mines adjacent to
it (or an actual mine).

E.g.
     "XX2X3X"
     "2XXXXX"
     "XX24X3"
     "1X34XX"
     "XXXXX3"
     "X3X3XX"

Consformer version of cpmpy/examples/minesweeper.py: the same model (no rewrite needed), for any game, with a generator
of random games: mines placed with probability bomb_rate, then each cell without a mine revealed with probability
reveal_rate (its number of adjacent mines). Every generated game has a solution (the mines it was generated from).

Generate a dataset (json list of games, X = -1), from the cpmpy folder:
    python cpmpy/consformer/examples/other_examples/minesweeper.py --size 8 --bomb-rate 0.2 --n-games 100 --out games.json
"""
import cpmpy as cp
import numpy as np

X = -1
S = [-1, 0, 1]  # for the neighbors of a cell


def get_model(game):
    game = np.asarray(game)
    rows, cols = game.shape

    # Variables (mine or not)
    mines = cp.boolvar(shape=game.shape, name="mines")

    model = cp.Model()
    for (r, c), val in np.ndenumerate(game):
        if val != X:
            # This cell cannot be a mine
            model += mines[r, c] == 0
            # Count neighbors
            model += (cp.sum(mines[r + a, c + b] for a in S for b in S
                             if r + a >= 0 and r + a < rows
                             and c + b >= 0 and c + b < cols)
                      == val)
    return model


def generate_games(size, bomb_rate, n_games, reveal_rate=0.6, seed=0):
    """n_games random size x size games (int arrays, X = -1 for unrevealed cells)."""
    rng = np.random.default_rng(seed)
    games = []
    for _ in range(n_games):
        mines = (rng.random((size, size)) < bomb_rate).astype(int)
        padded = np.pad(mines, 1)
        counts = sum(padded[1 + a:1 + a + size, 1 + b:1 + b + size] for a in S for b in S)  # mines in the 3x3 window
        revealed = (mines == 0) & (rng.random((size, size)) < reveal_rate)
        games.append(np.where(revealed, counts, X))
    return games


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Generates random minesweeper games (json list of games, X = -1).")
    parser.add_argument("--size", type=int, default=8, help="Side of the square grid")
    parser.add_argument("--bomb-rate", type=float, default=0.2, help="Probability of a mine in each cell")
    parser.add_argument("--reveal-rate", type=float, default=0.6, help="Probability that a cell without a mine is revealed")
    parser.add_argument("--n-games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="minesweeper_games.json")
    args = parser.parse_args()

    games = generate_games(args.size, args.bomb_rate, args.n_games, args.reveal_rate, args.seed)
    with open(args.out, "w") as f:
        json.dump([g.tolist() for g in games], f)
    print(f"{len(games)} games of {args.size}x{args.size} written to {args.out}")

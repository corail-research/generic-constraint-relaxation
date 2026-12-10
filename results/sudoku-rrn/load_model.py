"""Load one published Sudoku checkpoint into its original PyTorch architecture."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_model(method, seed, device="cpu"):
    """Return the selected ConsFormer in eval mode; paths resolve relative to this file."""
    manifest = json.loads((HERE / "results.json").read_text())
    runs = {(row["method"], row["seed"]): row for row in manifest["runs"]}
    if (method, seed) not in runs:
        raise ValueError(f"No published score and checkpoint for {method}, seed {seed}.")
    saved = runs[method, seed]["checkpoint"]
    path = HERE / saved["path"]
    if not path.is_file() or path.stat().st_size != saved["bytes"]:
        raise FileNotFoundError(f"Fetch this checkpoint from the repository root: git lfs pull --include='results/sudoku-rrn/{saved['path']}'")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != saved["sha256"]:
            raise ValueError(f"Checkpoint failed its SHA-256 check: {path}")
    if method == "original":
        sys.path.insert(0, str(ROOT / "Consformer"))
        from consformer.solvers import ConsFormer
    else:
        sys.path.insert(0, str(ROOT / "cpmpy"))
        from cpmpy.consformer.model.solvers import ConsFormer
    model = ConsFormer(**manifest["model_kwargs"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method")
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    net = load_model(args.method, args.seed)
    print(f"Loaded {args.method}, seed {args.seed}, {sum(p.numel() for p in net.parameters()):,} parameters")

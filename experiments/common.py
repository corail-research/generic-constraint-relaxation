"""Input checks and run-local output shared by the paper experiments."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

FILES = json.loads(Path(__file__).with_name("inputs.json").read_text())
DIMS = {"godel": 0, "lukasiewicz": 1, "product": 2}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_file(directory, name):
    path = directory / name
    spec = FILES[name]
    if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
        raise ValueError(f"Input differs from the paper dataset: {path}")
    return path


def sha_rows(rows):
    return hashlib.sha256(rows.cpu().contiguous().numpy().tobytes()).hexdigest()


def graphs(directory, colors, split, smoke):
    if smoke:
        gen = torch.Generator().manual_seed({"train": 311, "ood": 314, "id": 315}[split])
        a = torch.rand((8, 9, 9), generator=gen).tril(-1) > 0.6
        return a | a.transpose(1, 2)
    n = (50 if colors == 5 else 100) * (2 if split == "ood" else 1)
    part = "train" if split == "train" else "test"
    file = checked_file(directory, f"graphcoloring_{n}_vert_{colors}_color_{part}.pt")
    rows = torch.load(file, map_location="cpu", weights_only=True).bool()
    assert rows.shape == (9000 if part == "train" else 1200, n, n)
    return rows


def boards(directory, part, smoke):
    if smoke:
        # A valid Sudoku grid with a different pattern of missing clues in each set.
        count, seed = {"39_50_train": (5, 311), "39_50_test": (3, 312), "47_64_test": (4, 313)}[
            part
        ]
        gen = torch.Generator().manual_seed(seed)
        solution = torch.tensor([[(r * 3 + r // 3 + c) % 9 for c in range(9)] for r in range(9)])
        y = torch.nn.functional.one_hot(solution, 9).float().repeat(count, 1, 1, 1)
        mask = torch.rand((count, 9, 9, 1), generator=gen) < 0.55
        return y.masked_fill(mask, 0), y

    def load(name):
        path = checked_file(directory, f"{name}_{part}.pt")
        return torch.load(path, map_location="cpu", weights_only=True).float()

    return load("sudoku"), load("labels")

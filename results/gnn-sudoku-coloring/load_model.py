"""Load a validation-selected Sudoku or graph-coloring GNN from the release."""
import hashlib
import json
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/"experiment"),str(HERE.parents[1]/"cpmpy")]
from models import Coloring, Sudoku


def load_model(task, method, seed, device="cpu"):
    records=json.loads((HERE/"results.json").read_text())["runs"]
    rows=[r for r in records if (r["task"],r["method"],r["seed"])==(task,method,seed)]
    if not rows:
        raise ValueError(f"No published result for {task}, {method}, seed {seed}")
    row,=rows
    ck=row["checkpoint"]; file=HERE/ck["path"]
    if not file.exists() or file.stat().st_size!=ck["bytes"]:
        raise FileNotFoundError(f"From the repo root run git lfs pull --include='results/gnn-sudoku-coloring/{ck['path']}'")
    with file.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ck["sha256"]:
            raise ValueError("Checkpoint digest differs from the selection lock.")
    problem=(Sudoku("cpu",False,4 if task=="sudoku16" else 3) if task.startswith("sudoku")
             else Coloring(int(task[5:]),"cpu",False))
    problem.net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True),strict=True)
    return problem.net.to(device).eval()

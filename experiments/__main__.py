"""Run one paper experiment in an isolated process."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
# Use the two bundled source trees, even if pip's cpmpy is installed.
sys.path[:0] = [str(ROOT / "cpmpy"), str(ROOT / "Consformer")]

EXTRA = {
    "golfers": (3,),
    "magic": (4, 7),
    "interval": (3, 4),
    "nonogram": (3, 4, 5),
    "minesweeper": (4, 5, 6),
}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("sudoku", "color5", "color10", *EXTRA))
    p.add_argument(
        "--method",
        choices=("original", "dedicated", "product", "lukasiewicz", "godel", "cpsat"),
        default="product",
    )
    p.add_argument("--size", type=int, help="Table 4 problem size")
    p.add_argument("--loss", choices=("standard", "nll"))
    p.add_argument("--init", choices=("soft", "hard"))
    p.add_argument("--seed", type=int, choices=range(1479, 1484), default=1479)
    p.add_argument("--data", type=Path, help="Directory containing the input tensors")
    p.add_argument(
        "--output", type=Path, default=Path("runs"), help="Parent directory for run outputs"
    )
    p.add_argument(
        "--smoke", action="store_true", help="Short CPU run with temporary synthetic data"
    )
    a = p.parse_args(argv)
    if a.task in EXTRA:
        if a.size not in EXTRA[a.task]:
            p.error(f"choose --size from {EXTRA[a.task]} for {a.task}")
        if a.method not in ("product", "lukasiewicz", "cpsat"):
            p.error("Table 4 supports product, lukasiewicz and cpsat")
    elif a.size is not None:
        p.error("Only Table 4 tasks use --size")
    elif not a.smoke and a.data is None:
        p.error("Supply --data for Sudoku and graph coloring")
    if a.method == "cpsat":
        if a.init or a.loss:
            p.error("CP-SAT does not use an initialization or a neural loss")
    else:
        a.loss = a.loss or ("nll" if a.task in EXTRA else "standard")
        if a.method in ("original", "dedicated") and a.loss == "nll":
            p.error("The paper uses NLL with product, lukasiewicz and godel")
        a.init = a.init or (
            "hard" if a.task.startswith("color") and a.method != "original" else "soft"
        )
        if a.task == "sudoku" and a.init != "soft":
            p.error("The paper's Sudoku protocol uses soft initialization")
    if a.data:
        a.data = a.data.resolve()
    return a


def run(a, root):
    import torch

    from .common import seed_all, write_json

    if not __debug__:
        raise RuntimeError("Run without -O to retain the experiment checks")
    if a.method != "cpsat" and not a.smoke and not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA host for full training or --smoke to check the CPU pipeline")
    torch.set_num_threads(1)
    seed_all(a.seed)
    config = {k: getattr(a, k) for k in ("task", "size", "method", "init", "loss", "seed", "smoke")}
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "config.json", config)
    if a.method == "cpsat":
        from .cpsat import solve_all as experiment
    elif a.task == "sudoku":
        from .sudoku import train as experiment
    elif a.task.startswith("color"):
        from .coloring import train as experiment
    else:
        from .other import train as experiment
    result = {**config, **experiment(a, root)}
    write_json(root / "result.json", result)
    print(json.dumps(result, allow_nan=False))


def main():
    a = parse()
    if a.smoke:
        with TemporaryDirectory(prefix="consformer-smoke-") as tmp:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            os.environ["MPLCONFIGDIR"] = str(Path(tmp) / "mpl")
            run(a, Path(tmp) / "run")
    else:
        label = "_".join(
            str(v) for v in (a.task, a.size, a.method, a.loss, a.init, a.seed) if v is not None
        )
        run(a, a.output.resolve() / label)


if __name__ == "__main__":
    main()

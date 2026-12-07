#!/usr/bin/env python
"""
Benchmark of the global constraints (separate from the tests), from the cpmpy folder:
    python -m cpmpy.consformer.benchmark.run

    constants.py  what to run (edit it)
    cases.py      the problems: one function each
    validate.py   part A: is the loss of each problem right?
    overfit.py    part B: can a small ConsFormer learn it?
    tables.py     the tables, saved after each result in _results/benchmark/<date>/
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import torch

if torch.cuda.is_available():
    torch.set_default_device("cuda")

from cpmpy.consformer.benchmark import constants as cst
from cpmpy.consformer.benchmark.cases import PROBLEMS
from cpmpy.consformer.benchmark.overfit import overfit
from cpmpy.consformer.benchmark.tables import overfit_table, validation_report
from cpmpy.consformer.benchmark.validate import validate

OUTPUT_DIR = Path(__file__).resolve().parents[4] / "_results" / "benchmark"


def save(out, results, overfit_rows):
    config = {name: value for name, value in vars(cst).items() if name.isupper()}
    (out / "results.json").write_text(json.dumps({"config": config, "validation": results, "overfit": overfit_rows}, indent=1))
    (out / "validation.md").write_text(validation_report(results), encoding="utf-8")
    if overfit_rows:
        (out / "overfit.md").write_text(overfit_table(overfit_rows) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the default encoding of Windows cannot print the emojis
    names = list(PROBLEMS) if cst.CASES is None else cst.CASES
    assert set(names) <= set(PROBLEMS), f"Unknown problems: {set(names) - set(PROBLEMS)}"
    out = OUTPUT_DIR / datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    out.mkdir(parents=True)

    results, all_solutions, overfit_rows = [], [], []
    for name in names:
        print(f"A - {name}", flush=True)
        res, solutions = validate(name)
        results.append(res)
        all_solutions.append(solutions)
        save(out, results, overfit_rows)
    print(f"\n{validation_report(results)}", flush=True)

    if cst.RUN_OVERFIT:
        for res, solutions in zip(results, all_solutions):
            for row in overfit(res, solutions, out / "models"):
                overfit_rows.append(row)
                save(out, results, overfit_rows)
                print("B - " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        print(f"\n{overfit_table(overfit_rows)}")
    print(f"\nResults saved in {out}")


if __name__ == "__main__":
    main()

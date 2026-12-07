"""
Sudoku variants of ../sudoku_variants written explicitly for the consformer: each module is a standalone cpmpy model with
get_model(), equivalent to the original one (same variables, same solutions), where the constraints the consformer does not
support (see LIMITATIONS.md) are rewritten into supported ones. Each module's docstring lists its rewrites.
VARIANTS[N] is the explicit sudk-vN (problem "ex-sudk-vN" in main.py), None if it has no explicit version:
sudoku_schrodingers_rat (v5) is left out, its ~10k variables are too many to train.
"""
from . import (sudoku_chaos_killer, sudoku_chockablock, sudoku_ratrun1, sudoku_removeandrepeat,
               sudoku_schrodingers_flatmates, sudoku_zeroville)

VARIANTS = [sudoku_chaos_killer, sudoku_chockablock, sudoku_ratrun1, sudoku_removeandrepeat,
            sudoku_schrodingers_flatmates, None, sudoku_zeroville]

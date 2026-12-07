"""
Sudoku variants of ../sudoku_variants adapted to the consformer (see adapt.py), one module per variant with get_model().
VARIANTS[N] is the adapted sudk-vN (problem "ad-sudk-vN" in main.py), None if it has no adapted version:
sudoku_schrodingers_rat (v5) is left out, its adaptation takes ~13 min and its ~10k variables are too many to train.
"""
from . import (sudoku_chaos_killer, sudoku_chockablock, sudoku_ratrun1, sudoku_removeandrepeat,
               sudoku_schrodingers_flatmates, sudoku_zeroville)

VARIANTS = [sudoku_chaos_killer, sudoku_chockablock, sudoku_ratrun1, sudoku_removeandrepeat,
            sudoku_schrodingers_flatmates, None, sudoku_zeroville]

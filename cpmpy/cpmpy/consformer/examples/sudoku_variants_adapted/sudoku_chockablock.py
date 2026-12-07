"""
Adapted version of sudoku_variants/sudoku_chockablock.py for the consformer: the same model (same variables and solutions),
with its constraints rewritten by adapt.Adapter into supported ones.
Rewrites: abs (30), mod (3), max/min of the renbans (8), or with 3+ literals (33), alldifferent decomposed.
"""
import cpmpy as cp

from ..sudoku_variants import sudoku_chockablock as original
from .adapt import Adapter


def get_model():
    return cp.Model(Adapter().adapt(original.get_model().constraints))

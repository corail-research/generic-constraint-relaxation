"""
Adapted version of sudoku_variants/sudoku_removeandrepeat.py for the consformer: the same model (same variables and solutions),
with its constraints rewritten by adapt.Adapter into supported ones.
Rewrites: abs (5), max/min of the renban (2), c -> and(...) split into implications (720), alldifferent decomposed.
"""
import cpmpy as cp

from ..sudoku_variants import sudoku_removeandrepeat as original
from .adapt import Adapter


def get_model():
    return cp.Model(Adapter().adapt(original.get_model().constraints))

"""
Adapted version of sudoku_variants/sudoku_ratrun1.py for the consformer: the same model (same variables and solutions),
with its constraints rewritten by adapt.Adapter into supported ones.
Rewrites: max(path) == path[4,4] -> path[4,4] >= every cell (1), or with 3+ literals (128), boolean * integer (288), alldifferent decomposed.
"""
import cpmpy as cp

from ..sudoku_variants import sudoku_ratrun1 as original
from .adapt import Adapter


def get_model():
    return cp.Model(Adapter().adapt(original.get_model().constraints))

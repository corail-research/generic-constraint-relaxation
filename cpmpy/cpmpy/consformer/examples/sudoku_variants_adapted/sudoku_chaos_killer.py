"""
Adapted version of sudoku_variants/sudoku_chaos_killer.py for the consformer: the same model (same variables and solutions),
with its constraints rewritten by adapt.Adapter into supported ones.
Rewrites: multi-coefficient weighted sums (81), or with 3+ literals (80), boolean * integer (729), alldifferent decomposed.
"""
import cpmpy as cp

from ..sudoku_variants import sudoku_chaos_killer as original
from .adapt import Adapter


def get_model():
    return cp.Model(Adapter().adapt(original.get_model().constraints))

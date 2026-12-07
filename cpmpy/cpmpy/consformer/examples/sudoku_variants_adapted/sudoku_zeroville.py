"""
Adapted version of sudoku_variants/sudoku_zeroville.py for the consformer: the same model (same variables and solutions),
with its constraints rewritten by adapt.Adapter into supported ones.
Rewrites: nested and with 3+ literals (972), or with 3+ literals (486), multi-coefficient weighted sums (81), mod (8), abs (11).
"""
import cpmpy as cp

from ..sudoku_variants import sudoku_zeroville as original
from .adapt import Adapter


def get_model():
    return cp.Model(Adapter().adapt(original.get_model().constraints))

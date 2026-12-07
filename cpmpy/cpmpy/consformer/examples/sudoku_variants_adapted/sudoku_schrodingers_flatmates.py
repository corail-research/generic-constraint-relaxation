"""
Adapted version of sudoku_variants/sudoku_schrodingers_flatmates.py for the consformer: the same model (same variables and solutions),
with its constraints rewritten by adapt.Adapter into supported ones.
Rewrites: alldifferent decomposed into != (with it kept whole, a valid solution has a positive loss).
"""
import cpmpy as cp

from ..sudoku_variants import sudoku_schrodingers_flatmates as original
from .adapt import Adapter


def get_model():
    return cp.Model(Adapter().adapt(original.get_model().constraints))

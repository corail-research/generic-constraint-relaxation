#!/usr/bin/env python
"""
Sudoku problem in CPMpy for Cosnformer integration
"""

# load the libraries
# from cpmpy import *
# from cpmpy.tools.xcsp3 import read_xcsp3

from .sudoku import *


# TODO:
# develop in the consformer module some extensions to the constraint classes
# (just alldifferent at first) to try to get just a print of the "loss" depending on state of search
# and then need to get actual consformer model here...
# finally (bonus?), have a "stop" condition when instance solved, to not do for the ex. 2k iterations if unnecessary


if __name__ == "__main__":
    solve_sudoku_xcsp3()

#!/usr/bin/env python

from cpmpy import *
from cpmpy.tools.xcsp3 import *
from cpmpy.tools.xcsp3.xcsp3_cpmpy import *
# from .model import Model 


# model, variables = read_xcsp3("examples/my_test_sudoku.xml")
x = intvar(0, 3, shape=2)
model = Model(x[0] > x[1])



def myprint():
    pass
    # xval = x.value()
    # print(f"x={xval}, sum(x)={sum(xval)}")
# n = model.solveAll(display=myprint, solver="minizinc") # callback function without brackets 
n_sols, solver = model.solve(solver="ortools") # callback function without brackets 

vars = solver.user_vars
vals = [v.value() for v in solver.user_vars]

print(", ".join([f"{var.name} = {val}" for var,val in zip(vars, vals)]))


print("Nr of solutions:", n_sols)

# todo: try to understand what is user_vars that doesn't seem to exist
# compare with the "good" model without xcsp3 to see if it exists then
# then check if it's a problem with the ortools solver that doesn't have it??
# otherwise, well need another piste
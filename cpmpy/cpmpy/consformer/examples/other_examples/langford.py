"""
Langford's number problem in cpmpy.

Problem 024 on CSPlib
https://www.csplib.org/Problems/prob024/

Arrange 2 sets of positive integers 1..k to a sequence, such that, following the first occurrence of an integer i,
each subsequent occurrence of i, appears i+1 indices later than the last.
For example, for k=4, a solution would be 41312432

Model created by Hakan Kjellerstrand, hakank@hakank.com
See also my cpmpy page: http://www.hakank.org/cpmpy/

Modified by Ignace Bleukx

Consformer version of cpmpy/examples/csplib/prob024_langford.py: the same model, which needs no rewrite.
Size: k, the number of integers (a solution exists iff k mod 4 is 0 or 3).
"""
import cpmpy as cp


def get_model(k=8):
    if not (k % 4 == 0 or k % 4 == 3):
        raise ValueError(f"Langford: no solution for k={k}, unless k mod 4 == 0 or k mod 4 == 3")

    position = cp.intvar(0, 2 * k - 1, shape=2 * k, name="position")
    solution = cp.intvar(1, k, shape=2 * k, name="solution")

    model = cp.Model()
    model += [cp.AllDifferent(position)]

    for i in range(1, k + 1):
        model += [position[i + k - 1] == position[i - 1] + i + 1]
        model += [i == solution[position[i - 1]]]
        model += [i == solution[position[k + i - 1]]]

    # symmetry breaking
    model += [solution[0] < solution[2 * k - 1]]

    return model

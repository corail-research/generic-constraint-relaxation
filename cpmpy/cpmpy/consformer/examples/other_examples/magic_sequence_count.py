"""
Magic sequence in cpmpy.

Problem 019 on CSPlib
https://www.csplib.org/Problems/prob019/

A magic sequence of length n is a sequence of integers x0 . . xn-1 between
0 and n-1, such that for all i in 0 to n-1, the number i occurs exactly xi
times in the sequence. For instance, 6,2,1,0,0,0,1,0,0,0 is a magic sequence
since 0 occurs 6 times in it, 1 occurs twice, ...

Model created by Hakan Kjellerstrand, hakank@hakank.com
See also my cpmpy page: http://www.hakank.org/cpmpy/

Modified by Ignace Bleukx, ignace.bleukx@kuleuven.be

Consformer version of cpmpy/examples/csplib/prob019_magic_sequence.py, with the global function Count (for comparison
with magic_sequence.py, which writes the counts as sums): x[i] == Count(x, i). Same model otherwise, without the two
redundant constraints ("speedup search"), implied by the counts:
- sum(x * arange(n)) == n: a linear sum with several coefficients, not supported by the consformer (see LIMITATIONS.md).
  Implied: sum_i i * x[i] = sum_i i * #{j : x[j] == i} = sum_j x[j] = n.
- sum(x) == n: supported, but its sum ranges over 0..n(n-1), which widens the augmented domain of every variable from
  about n to n^2 values. Implied: sum_i x[i] = sum_i #{j : x[j] == i} = n (each x[j] is one of the values 0..n-1).
Size: n, the length of the sequence (a solution exists for n >= 7, and for n = 4, 5).
"""
import cpmpy as cp


def get_model(n=10):
    x = cp.intvar(0, n - 1, shape=n, name="x")

    model = cp.Model()
    # constraints
    for i in range(n):
        model += x[i] == cp.Count(x, i)

    return model

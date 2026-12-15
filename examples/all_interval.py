"""
All interval series in cpmpy.

Problem 007 on CSPlib
https://www.csplib.org/Problems/prob007/

Given the twelve standard pitch-classes (c, c#, d, ...), represented by numbers 0,1,...,11, find a series in which each
pitch-class occurs exactly once and in which the musical intervals between neighbouring notes cover the full set of
intervals from the minor second (1 semitone) to the major seventh (11 semitones).

Model created by Hakan Kjellerstrand, hakank@hakank.com
See also my cpmpy page: http://www.hakank.org/cpmpy/

Modified by Ignace Bleukx, ignace.bleukx@kuleuven.be

Consformer version of cpmpy's examples/csplib/prob007_all_interval.py: the same model (same variables, same solutions),
with the constraint the consformer does not support rewritten into an equivalent one (see docs/LIMITATIONS.md):
- diffs == abs(x[i+1] - x[i]) -> (diffs == x[i+1] - x[i]) | (diffs == x[i] - x[i+1])
Size: n, the length of the series.
"""
import cpmpy as cp


def get_model(n=12):
    x = cp.intvar(1, n, shape=n, name="x")
    diffs = cp.intvar(1, n - 1, shape=n - 1, name="diffs")

    model = cp.Model()
    model += [cp.AllDifferent(x),
              cp.AllDifferent(diffs)]

    # diffs == abs(x[1:] - x[:-1])
    model += [(diffs[i] == x[i + 1] - x[i]) | (diffs[i] == x[i] - x[i + 1]) for i in range(n - 1)]

    model += [x[0] < x[-1]]  # mirroring array is equivalent solution
    model += [diffs[0] < diffs[1]]  #

    return model

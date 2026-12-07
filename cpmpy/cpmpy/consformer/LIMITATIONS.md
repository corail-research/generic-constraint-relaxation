# Known limitations

What happens: **error** = explicit exception · **crash** = unexpected Python exception · **silently wrong** = no error, wrong loss · **inexact** = approximate on fractional predictions, exact on one-hot ones · **by design** = expected behaviour.
Errors and crashes occur when the instances are initialized, before training, unless stated otherwise.

## Unsupported constraints and expressions
- **Free auxiliary variables** — *error.* Synthetic variables must be computed from other variables. A decomposition that introduces a variable which is only constrained, never defined, is rejected ("un-definable (cycle or free aux var)"). This includes `Regular`, whose automaton states are free variables constrained by `Table` constraints (see `examples/other_examples/nonogram_regular.py`).
- **Product of two integer variables (`x * y`)** — *crash.* CPMpy linearizes it with an array of free auxiliary variables, which fails during decomposition (`TypeError: unhashable type: 'NDVarArray'`).
- **Product of a boolean and an integer (`b * x`)** — *inexact (code analysis, not yet tested).* The product is computed correctly, but CPMpy also adds two redundant implications, which add a spurious loss on fractional predictions.
- **Modulo and integer division (`x % 2`, `x // 3`)** — *error* ("un-definable (cycle or free aux var)"). CPMpy decomposes them with free quotient/remainder variables (`x == 2*q + r`).
- **Linear sums with several coefficients (`2*x + 3*y <= 5`)** — *error* ("argument inside primitive builder is None or unknown to cse_map"). Only single-term weighted sums are built; `c * x` and plain sums `x + y + 1` work. CPMpy also builds them from mixed expressions such as `9*(x - 1) + y`.
- **`abs`, `max`, `min`, and/or with 3+ operands inside an expression** — *error* ("No known decomposition found"). This includes globals that CPMpy decomposes into them, such as `NValue` and `Precedence`.
- **`Element` with an index that can be out of the array** — *error* ("un-definable (cycle or free aux var)"). CPMpy makes it safe with a free auxiliary variable: the domain of the index must be within `0..n-1`. Caught by `tests/limitations/test_limitations.TestElementIndexOutOfArray`.
- **`Element` on an array of numpy booleans** — *crash* (`AttributeError: 'numpy.bool' object has no attribute 'is_bool'`). Use 0/1 integers.
- **`NDElement`** — *error.* Its decomposition needs a linear sum with several coefficients (see above).
- **`Table`** — *crash* (`AttributeError: 'numpy.int32' object has no attribute 'is_bool'`).
- **Constants outside the augmented domain** — *error.* A constant must lie within the range of values shared by all variables of the dataset (checked at the first training step for constants inside an expression).

## Silent issues
- **Clauses with 3+ literals as constraints (`a | b | c`)** — *silently wrong.* The parallel loss keeps only the first two literals, so valid solutions get a positive loss (e.g. `a | b | c` with only `c` true has a loss of 1). The sequential loss raises an assertion instead. Caught by `tests/limitations/test_limitations.TestThreeLiteralClause`.
- **Solved check by the loss (`SOLVED_CHECK_BY_LOSS`)** — *by design.* The loss of a solution of an instance with a clause of 3+ literals (above) can be positive. Such instances are detected (`criterion.loss_check_misses_solutions`) and a warning is printed, but they may not stop at their solutions: they keep iterating, and only the final prediction is checked by cpmpy (`get_accuracy`), so a solution reached earlier can be missed. Turn the flag off for such instances.

## Approximations
- **Shared sub-expressions** — *inexact.* Operands of sub-expressions are combined as independent (`use_nested_loss_dim=False`) or with the fixed dependence of `loss_dim` (`True`), and the operands of a top-level constraint always with that of `loss_dim`, even when they share variables (e.g. `(x + y) - x`, `x + y <= x`).
- **Equivalent formulations under Gödel / Łukasiewicz** — *inexact.* With `loss_dim` 0 or 1 (on top-level constraints always, inside expressions with `use_nested_loss_dim=True`), `x == y` and `x <= y & x >= y`, or `a -> b` and `a <= b` on booleans, can give different losses.
- **Order of long sums under Łukasiewicz** — *inexact.* With `use_nested_loss_dim=True` and `loss_dim=1`, the value of a sum of 3+ integer terms depends on their order.
- **`Element` ignores `loss_dim`** — *by design.* The index and the items are always combined as independent (weighted combination), even with `use_nested_loss_dim=True`: coupling them would make the result depend on the order of the array.
- **Scale of the dedicated relaxations** — *by design.* `alldifferent` and `gcc` losses are not probabilities and can exceed 1, unlike every other constraint, so they weigh more in the total loss.
- **Saturation under Gödel / Łukasiewicz** — *by design.* Łukasiewicz gives zero loss and zero gradient on diffuse predictions (e.g. `!=` on uniform rows), and Gödel sends the gradient to one side of `min`.

## Verified (tests/test_invariants.py)
- A static instance with a repeated dataset and the same instance copied into a dynamic batch give the same losses and gradients.
- With `loss_dim=2`, `use_nested_loss_dim=True` and `False` give the same losses.
- CPMpy solutions have zero loss for every `loss_dim` and `use_nested_loss_dim`, on simple constraints and on decomposed globals (AllEqual, Increasing/Decreasing, AllDifferentExcept0, Count, Among, Xor, IfThenElse, NoOverlap). `alldifferent` and `gcc` are excluded because of their dedicated losses.

## Cost
- **Domain size** — *by design.* Variables need contiguous integer domains, and all instances share one range of values. Wide expressions (e.g. products) enlarge it for the whole dataset, and memory grows with it.
- **Number of variables** — *by design.* Each dataset row holds a dense N × N adjacency matrix (a static model without data repeats it `synthetic_dataset_size` times), and attention is N × N per assignment. Memory is quadratic in N: with ~10k variables, the adjacency alone takes 0.8 GiB per row.

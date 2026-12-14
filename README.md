# Generic ConsFormer experiments

Run one method, task and seed with `python -m experiments` from this directory.
The runner imports the [CPMpy fork](cpmpy/cpmpy/consformer/) and the
[original ConsFormer baseline](Consformer/) directly from this checkout.

## Quick check

Use Python 3.11 or 3.12. The CPU checks generate tiny inputs and remove
their temporary checkpoints automatically.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments color5 --method product --loss nll --smoke
python -m experiments sudoku --method original --smoke
python -m unittest discover -s tests
```

## Sudoku and graph coloring

For full training, use a CUDA machine. The reference graph jobs ran on
one H100 with PyTorch 2.5.1 and CUDA 12.4. Extract the
[ConsFormer data](https://drive.google.com/file/d/1WP-g_7yXl0yKSbQkUAaICYVHEpJF7dgH/view)
on the compute host. Set the paths below to the directories holding the
corresponding `.pt` files. The runner verifies the [input checksums](experiments/inputs.json).
Graph constraints are compiled from the adjacency tensors on each run.

```sh
SUDOKU=/path/to/sudoku
GRAPHS=/path/to/graphcoloring
python -m experiments sudoku --data "$SUDOKU" --method godel --loss nll --seed 1479
python -m experiments color5 --data "$GRAPHS" --method original --seed 1479
python -m experiments color5 --data "$GRAPHS" --method original --init hard --seed 1479
python -m experiments color10 --data "$GRAPHS" --method lukasiewicz --loss standard --seed 1479
python -m experiments color10 --data "$GRAPHS" --method cpsat
```

| Method | Loss | Sudoku start | Graph start |
|---|---|---|---|
| `original` | standard | soft | soft by default, hard control |
| `dedicated` | standard | soft | hard |
| `product`, `lukasiewicz`, `godel` | standard or nll | soft | hard |
| `cpsat` | — | — | — |

For a graph ablation, pass `--init soft` or `--init hard`. The same rule applies
to training, validation and evaluation. Dedicated and Product use the same
graph edge penalty. One Product run covers both standard graph rows.

| Task | Layers | Epochs | Selection | Maximum test refinements |
|---|---:|---:|---|---:|
| `sudoku` | 7 | 5,000 | 1,000 SATNet boards | 2,000 |
| `color5` | 3 | 3,000 | 500 graphs | 2,300 |
| `color10` | 7 | 5,000 | 500 graphs | 1,450 |

Each neural run saves the earliest minimum validation loss measured every
ten epochs with ten refinements. Sudoku trains on 9,000 SATNet boards.
The selected model scores the 18,000 RRN boards before scoring SATNet.
The SATNet ID split also served for selection. Recording ID solve counts
for the generic methods is an addition to the archived Sudoku runner.
Graph coloring trains on 8,500 graphs using split seed 64031 and evaluates
1,200 graphs each at the training size and twice that size.

Use seeds 1479 through 1483. Report the mean and sample standard deviation of
the five per-seed solve percentages. The default output directory is
`runs/<task>_<method>_<loss>_<init>_<seed>/`. Pass `--output` to change its parent.
Each run writes its own configuration and `result.json` with solved and total counts.
An existing run directory is never overwritten.

## Additional CSPs

The additional tasks generate their own inputs. The commands implement
a documented comparison using the local problem definitions. The original
Table 4 run settings and CP-SAT logs have not been verified.

```sh
python -m experiments golfers --size 3 --method product --loss standard
python -m experiments nonogram --size 4 --method lukasiewicz --loss nll
python -m experiments magic --size 7 --method cpsat
```

| Task | Sizes |
|---|---|
| `golfers` | 3 |
| `magic` | 4, 7 |
| `interval` | 3, 4 |
| `nonogram` | 3, 4, 5 |
| `minesweeper` | 4, 5, 6 |

These tasks default to soft starts and NLL. They evaluate the final epoch
on 500 draws, including repeated instances. Social golfers also has a
standard-loss comparison. CP-SAT uses six workers and ten seconds per instance.
The constraint checks can be run separately with
`(cd cpmpy && python -m cpmpy.consformer.benchmark.run)`.

The model sources start from [generic-consformer f3a9a09](https://github.com/corail-research/generic-constraint-relaxation/tree/f3a9a09f93127cec84e688b8a572641126bd6ff2)
and [upstream ConsFormer 1479d0e](https://github.com/khalil-research/ConsFormer/tree/1479d0e1c01666d5ed395e0071a367aca536788c).
The training entry points use the checkpoint schedules and initialization
controls described above. See the [CPMpy license](cpmpy/LICENSE) and
[ConsFormer license](Consformer/LICENSE).

# GNN loss decomposition on Sudoku and graph coloring

**100 of 100 runs verified.** The experiment asks whether a generic loss derived from a CPMpy model can match a strong problem-specific loss on the same GNN. Each of four benchmark settings has five objectives and five paired training seeds (1479–1483). Within each seed, the five methods use the same initial weights, examples, optimizer settings and inference budget for every loss on that task. Every percentage below measures complete valid assignments.

| Held-out benchmark | Dedicated | Gödel | Łukasiewicz | Product | Product + negative log |
|---|---:|---:|---:|---:|---:|
| 9×9 Sudoku · RRN | 65.34 ± 3.10 (5/5) | 67.82 ± 0.77 (5/5) | 68.20 ± 1.71 (5/5) | 68.17 ± 1.22 (5/5) | 67.60 ± 1.74 (5/5) |
| 5 colors · 100 vertices | 31.38 ± 4.61 (5/5) | 22.03 ± 8.40 (5/5) | 0.00 ± 0.00 (5/5) | 19.13 ± 6.75 (5/5) | 33.25 ± 5.69 (5/5) |
| 10 colors · 200 vertices | 2.35 ± 1.49 (5/5) | 0.00 ± 0.00 (5/5) | 0.00 ± 0.00 (5/5) | 0.03 ± 0.07 (5/5) | 3.25 ± 1.90 (5/5) |
| 16×16 Sudoku · held-out | 0.27 ± 0.37 (5/5) | 0.53 ± 0.56 (5/5) | 0.13 ± 0.30 (5/5) | 0.40 ± 0.37 (5/5) | 0.13 ± 0.30 (5/5) |

Entries show mean solve percentage, sample standard deviation when available, and completed seeds. The JSON includes exact solve counts, the selection epoch and loss, and differences in percentage points against the dedicated baseline on matched seeds. [Downloadable results](results.json)

The same coloring checkpoints were also evaluated on 1,200 held-out graphs at the training size. These solve percentages use the same budget of 64 restarts of 100 steps, so both tables can be read together to see how doubling the vertex count affects performance.

| Held-out benchmark at training size | Dedicated | Gödel | Łukasiewicz | Product | Product + negative log |
|---|---:|---:|---:|---:|---:|
| 5 colors · 50 vertices | 76.80 ± 2.10 (5/5) | 75.40 ± 2.82 (5/5) | 0.17 ± 0.33 (5/5) | 73.48 ± 3.56 (5/5) | 77.78 ± 1.44 (5/5) |
| 10 colors · 100 vertices | 22.88 ± 6.16 (5/5) | 2.67 ± 1.24 (5/5) | 0.00 ± 0.00 (5/5) | 2.98 ± 4.71 (5/5) | 23.68 ± 13.11 (5/5) |

## Models and graphs

**Sudoku.** A cell is a node. Edges join cells sharing a row, column or box. The seven-layer GNN averages learned messages over each node’s peers, with width 128, 2-D position embeddings, residual blocks and a digit readout. Clues stay fixed. The solver starts blanks from random one-hot digits and updates a random half per refinement. The 9×9 graph has 81 nodes and 810 distinct undirected edges. The 16×16 graph has 256 nodes and 4,992 edges. The two board sizes train separate weights. The dedicated GNN penalizes the squared deviation of each digit count from one in every unit. These GNNs retain the earlier GNN initialization, which differs from the soft initialization in the Transformer campaign. Comparisons between losses within a GNN hold initialization fixed. [Message-passing implementations](experiment/models.py)

**Coloring.** The recurrent GNN uses the RUN-CSP symmetric learned messages, mean aggregation, width-128 LSTM, and categorical readout, adapted for five or ten colors. The dedicated objective is the negative log probability of different endpoint colors. Both the dedicated and generic arms train through 25 recurrent steps with a discount of 0.95. [RUN-CSP baseline](https://github.com/toenshoff/RUN-CSP/tree/946a5ac01ce04a718a5502f16ad164a32917be60) · [Adapted network and dedicated objective](experiment/models.py)

**Generic losses.** Sudoku declares one CPMpy AllDifferent for every row, column and box. Coloring declares AllDifferent on edge-disjoint triangles and on the remaining edges. CPMpy decomposes these constraints to inequalities. The compiler verifies the endpoints against every input graph, including the mapping back to the original vertex numbers. Across all generic methods the GNN’s probabilities pass through the native augmented-prediction builder and loss evaluator at revision `f3a9a09f9312`. Each compiled unequal pair has violation mass equal to the sum over digits or colors of min(p,q) for Gödel, max(p+q−1,0) for Łukasiewicz, or p×q for Product. The negative-log variant adds −log(max(1−violation, 10⁻⁶)) per pair. Losses are normalized per pair. On coloring, negative-log Product recovers the dedicated objective up to rounding and their different numerical floors. This arm is an implementation control. [CPMpy bridge](experiment/compiled.py) · [Native evaluator](../../cpmpy/cpmpy/consformer/model/criterion.py)

## Splits, selection and solving budgets

| Benchmark | Training set | Checkpoint selection | Final evaluation |
|---|---|---|---|
| 9×9 Sudoku | 9,000 SATNet boards | 1,000 SATNet boards | 18,000 harder RRN boards |
| 16×16 Sudoku | 2,333 distinct puzzles | 264 distinct puzzles | 150 held-out puzzles from the same archive |
| 5-color graphs | 8,500 graphs with 50 vertices | 500 disjoint 50-vertex graphs | 1,200 with 50 vertices and 1,200 with 100 |
| 10-color graphs | 8,500 graphs with 100 vertices | 500 disjoint 100-vertex graphs | 1,200 with 100 vertices and 1,200 with 200 |

Sudoku trains for 5,000 epochs using AdamW at 0.0001. The batch sizes are 512 on 9×9 and 128 on 16×16. Selection uses the lowest method-specific validation loss at refinement step 10, evaluated every ten epochs. Coloring trains for 20 epochs with batch size 64, using Adam at 0.001 with the RUN-CSP learning-rate decay. It selects the lowest held-out discounted 25-step loss, checked every epoch. Validation RNGs are fixed within a seed. In both cases ties retain the earlier checkpoint. Each run records the SHA-256 of the winning weights before it opens the final evaluation tensors.

The 16×16 split preserves the archive’s last 150 puzzles. Earlier rows are deduplicated, and a fixed hash of solution groups separates training and validation. Solution labels are used for splitting and checking clues. All weight updates use constraint losses. Sudoku’s primary metric is a valid whole board within one 2,000-step trajectory. Coloring’s primary metric is a proper coloring within 64 restarts of 100 steps. Single-trajectory results at 2,300 steps for five colors and 1,450 for ten colors are also recorded. Successful witnesses are checked against clues and Sudoku units or every original graph edge. These archives have been studied previously. The per-run selection and evaluation roles above describe this campaign. [Training and selection](experiment/worker.py) · [Verification of solutions](experiment/evaluate.py)

The scheduler preempted the initial eight workers. Completed runs were retained. Incomplete original runs restarted from their recorded seeds. Replacement workers save the model, optimizer, selection trace and best checkpoint every 50 Sudoku epochs and every coloring epoch. CPU tests on all four tasks reproduced the uninterrupted selected weights and evaluation records across a forced interruption. [Recovery training code](experiment/recoverable_worker.py)

## Load an individual model

With this private checkout, Python 3.12, PyTorch and the project dependencies installed, fetch the desired state dictionary from Git LFS. Replace the task, method and seed with a completed entry in `results.json`. The loader verifies its size and SHA-256 and loads the parameters strictly. [Loader](load_model.py)

```sh
git lfs pull --include='results/gnn-sudoku-coloring/checkpoints/color5/specific/1479.pt'
cd results/gnn-sudoku-coloring
```

```python
import json
from pathlib import Path
from load_model import load_model

results = json.loads(Path("results.json").read_text())
model = load_model("color5", "specific", 1479, device="cpu")
```

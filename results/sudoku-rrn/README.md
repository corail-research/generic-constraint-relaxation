# Sudoku on RRN with SATNet validation-loss selection

29 of 30 runs have a verified score and checkpoint. A dash marks a pending run. The means below use the completed seeds in each row. Each entry measures the percentage of 18,000 RRN puzzles solved completely within 2,000 refinement steps. Product with the negative-log penalty solved **68.95%** on average. It gained **6.19 percentage points** over the original ConsFormer across the 4 matched seeds and won on 4 of them. Gödel solved **0** RRN puzzles across 5 runs.

| Training loss | 1479 | 1480 | 1481 | 1482 | 1483 | Mean ± SD (%) |
|---|---:|---:|---:|---:|---:|---:|
| Original ConsFormer | 64.37 | 64.11 | 62.05 | 60.50 | 61.29 | 62.46 ± 1.71 |
| Dedicated CPMpy | 64.69 | 58.99 | 66.97 | 62.47 | 66.27 | 63.88 ± 3.23 |
| Gödel | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ± 0.00 |
| Łukasiewicz | 66.71 | 66.36 | 65.27 | 69.06 | 68.53 | 67.19 ± 1.57 |
| Product | 66.65 | 67.22 | 66.22 | 66.16 | 66.46 | 66.54 ± 0.43 |
| Product + negative log | 68.14 | 69.54 | 68.67 | 69.44 | — | 68.95 ± 0.66 |

SD is the sample standard deviation across training seeds. Each seed sees the same RRN puzzles. The original ConsFormer row comes from retraining the authors’ implementation under this protocol. The table covers 9×9 Sudoku with a Transformer. Larger boards, graph coloring and GNNs require separate benchmarks.

## What selected the checkpoint?

| Stage | Boards | What the trainer or evaluator did |
|---|---:|---|
| Weight updates | 9,000 SATNet training puzzles (39–50 blanks) | Trained from scratch for 5,000 epochs using the assigned constraint loss, AdamW, learning rate 0.0001 and batch size 512. |
| Checkpoint selection | 1,000 separate SATNet puzzles (39–50 blanks) | Scored each checkpoint after 10 refinement steps, every 10 epochs from epoch 10 through 5,000. Saved the first strict minimum of that method’s validation loss over 500 checks. |
| Final score | 18,000 RRN puzzles (47–64 blanks) | Froze and hashed the selected weights, then made RRN available to the evaluator. Counted a puzzle when the solver produced a valid whole board within 2,000 steps. |

The distributed SATNet validation file is named `sudoku_39_50_test.pt`. The wrapper checked the boards in both loaders against their source tensors at the trainer boundary. The three files have zero pairwise exact input-board overlaps. Training loss, blank-cell accuracy, and RRN accuracy had no role in choosing the checkpoint. The validation losses are on different scales across methods. RRN had already been examined during earlier development, so the checkpoint separation documented here applies to this campaign. The JSON records dataset hashes, the chosen epoch and validation loss, and the hash of the evaluation artifact for every run. [Run records and dataset identities](results.json)

The fork’s driver accepts a pair of problems. Running its ordinary training and evaluation path together would feed the second problem’s data into checkpoint selection. The campaign instead called training with `(train_problem, train_problem)` and evaluation disabled, locked the best checkpoint, then called evaluation with `(train_problem, "sudoku-ood")` and training disabled. We aligned the fork’s first validation to epoch 10 and made three syntax-only f-string edits for Python 3.11. The original implementation used its own trainer and official iterative evaluator with the same split, checkpoint schedule and solving budget. [Fork data routing](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/main.py#L100-L127) · [Fork checkpoint comparison](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/model/trainer.py#L329-L342) · [Original entry point](https://github.com/khalil-research/ConsFormer/blob/1479d0e1c01666d5ed395e0071a367aca536788c/main_sudoku.py) · [Original evaluator](https://github.com/khalil-research/ConsFormer/blob/1479d0e1c01666d5ed395e0071a367aca536788c/consformer/trainer.py)

In the campaign wrapper, the split change and lock occur in this order (excerpt from the recorded training bundle).

```python
entry.EVAL = False
entry.main((train_problem, train_problem), params.copy(), entry.BASE_FOLDERS[0])
best, = Path(entry.BASE_FOLDERS[0]).glob("*_best")
stage_final(folder, data_dir, best, smoke)
entry.TRAIN, entry.EVAL = False, True
entry.main((train_problem, final_problem), params.copy(), entry.BASE_FOLDERS[0])
```

`stage_final` checks that the RRN test file is absent, writes the selected checkpoint’s SHA-256, and only then stages RRN. The dedicated and generic models all used this path.

## Model and losses

Each cell is a token with nine possible digits. The network embeds the current argmax digit and its 2-D board position, applies seven Transformer layers (width 128, three heads, dropout 0.1), and predicts nine digit logits. Attention is unrestricted. Each update samples a subset of blank cells at threshold 0.5 and uses Gumbel-softmax at temperature 0.1. Clues stay fixed. Unfilled cells start from `softmax(rand)`. All methods share these settings. [Fork solver](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/model/solvers.py) · [Original solver](https://github.com/khalil-research/ConsFormer/blob/1479d0e1c01666d5ed395e0071a367aca536788c/consformer/solvers.py)

Original ConsFormer uses the authors’ Sudoku-specific mean-squared digit-count penalty. The dedicated CPMpy variant keeps the 27 `AllDifferent` constraints and penalizes deviations from one occurrence per digit in each row, column and box. The generic variants use a CPMpy Sudoku model that explicitly emits the equivalent pairwise `!=` constraints. The model builder emits 27 × 36 = 972 comparisons. The compiler merges pairs that share two units, leaving **810 distinct cell pairs** in the training loss (81 cells × 20 peers ÷ 2). The code constructs these comparisons directly. No automatic decomposition of an opaque Sudoku constraint is needed in this experiment. [Sudoku model builders](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/sudoku.py#L10-L48) · [Duplicate removal](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/instance.py#L344-L359) · [CPMpy loss implementation](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/model/criterion.py#L139-L250)

For neighboring cells with digit probabilities `p` and `q`, the violation mass of `p != q` is the sum of the following expression over digits `d`.

| Method | Per-digit expression | Loss for the pair |
|---|---|---|
| Gödel | `min(p[d], q[d])` | Sum |
| Łukasiewicz | `max(p[d] + q[d] − 1, 0)` | Sum |
| Product | `p[d] × q[d]` | Sum |
| Product + negative log | `p[d] × q[d]` | `−log(max(1 − sum, 1e−6))` |

## Why Gödel broke down

**The selected models learned a substitution rule.** For each Gödel seed, we fitted a nine-entry table mapping the current digit to the proposed next digit on 32 SATNet validation boards. We then used the table to predict the model’s proposals at refinement step 10 on 32 different boards. It predicted **all 741 updated cells** on **5 of 5 seeds**. Different training seeds learned different tables. For example, the same provisional digit 1 was mapped to 5 by seed 1479 and to 9 by seed 1480.

A second probe rotated all digits in both the clues and provisional assignments and held the update mask fixed. Sudoku symmetries preserve solutions under that rotation. Product’s proposals followed the rotation on **98.5%** of updated cells (seed 1479). The final column shows how often each Gödel model did the same.

| Gödel seed | Selected epoch | Selected blank-cell accuracy | Best blank-cell accuracy over 500 checks | Digit-table agreement | Digit-rotation agreement |
|---|---:|---:|---:|---:|---:|
| 1479 | 200 | 11.17% | 11.53% | 100.0% | 0.0% |
| 1480 | 3530 | 11.16% | 11.46% | 100.0% | 20.7% |
| 1481 | 260 | 11.02% | 11.49% | 100.0% | 0.0% |
| 1482 | 160 | 11.41% | 11.63% | 100.0% | 34.5% |
| 1483 | 4500 | 11.25% | 11.51% | 100.0% | 11.8% |

The validation curves show when the failure appeared. Blank-cell accuracy stayed near the nine-way chance rate of **11.11%**. Across all 500 checks, **5 of 5 seeds** never solved a whole validation board within 10 iterations. In the first two seeds the mean top-digit probability already exceeded 99.999% in the 64-board probe. This combination of confidence, chance-level accuracy and stable substitutions explains why a different checkpoint choice offers little help here. Repeat the measurement with `python probe_godel.py godel 1479 /path/to/sudoku` after fetching that checkpoint and the SATNet validation tensors. [Probe code](probe_godel.py) · [Measurements, confidence and substitution tables](results.json)

**The loss gives a reason this shortcut can pay.** If two neighboring cells are uniform, their Gödel penalty is 1. Making just one cell confident in *any* digit lowers it to 1/9, even though no information about the correct digit was used. Product assigns 1/9 to both states. With soft initialization and partial updates, a cell often has neighbors whose probabilities are still diffuse. A confident substitution can therefore lower the Gödel loss before the model learns to use clues. The checkpoint probe establishes the behavior. The relative contributions of initialization, the loss and unrestricted attention remain open.

We also checked the production CPMpy loss and its gradient against an independent calculation over all 810 Sudoku peer pairs. On four random soft boards the total losses agreed exactly in float64 and the largest difference in a logit gradient was **2.3 × 10⁻¹⁵ or less**. A known solution scored zero and a board containing only the digit 1 scored 810. These checks support the implementation of the specified Gödel loss. They do not establish which training change would prevent collapse. [Loss and gradient check](check_godel_loss.py)

An earlier run at the same seed (1479), with one-hot random initialization, peer-masked attention and a different code revision and training budget, solved **12,142 / 18,000 (67.46%)**. That result rules out a universal inability of the Gödel formulation to solve Sudoku. Several settings changed together, so it cannot identify the cause on its own. A controlled test would vary only soft versus one-hot initialization first and compare validation solve rate and the same digit-substitution probe. [Historical run configuration and score](results.json)

## Load the results or a model

`results.json` contains the exact solve counts, unrounded rates (fractions from 0 to 1), sample standard deviations, per-seed gains, checkpoint locations and SHA-256 digests. Each checkpoint is a PyTorch state dictionary of the validation-selected model. The loader checks its length and digest before loading it strictly into the original architecture. Each published file was read back from GitHub LFS and hash-checked. Every model also passed a CPU forward pass on two SATNet boards with finite outputs, normalized probabilities and preserved clues. [Machine-readable results](results.json) · [Model loader](load_model.py) · [Weights by method and seed](checkpoints/)

With access to this private repository, Git LFS and Python 3.12, run these commands on the machine where you want the selected model. The clone and sparse checkout skip large files until you explicitly fetch one.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse --branch results/sudoku-rrn-satnet-2026-12 https://github.com/corail-research/generic-consformer.git
cd generic-consformer
git lfs install --local
GIT_LFS_SKIP_SMUDGE=1 git sparse-checkout set --no-cone '/results/sudoku-rrn/' '/Consformer/consformer/' '/cpmpy/cpmpy/'
git lfs pull --include='results/sudoku-rrn/checkpoints/product_neglog/1479.pt'
python -m pip install torch numpy natsort ortools
cd results/sudoku-rrn
python load_model.py product_neglog 1479
```

```python
import json
from pathlib import Path
from load_model import load_model

results = json.loads(Path("results.json").read_text())
row = next(r for r in results["runs"] if r["method"] == "product_neglog" and r["seed"] == 1479)
print(row["rrn_solved"], row["rrn_total"], row["best_epoch"])
model = load_model("product_neglog", 1479, device="cpu")
```

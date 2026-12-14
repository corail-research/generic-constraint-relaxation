# Does NLL improve ConsFormer?

**Yes for graph coloring at the reported budgets. Sudoku depends on the experimental protocol.** This audit covers every explicit standard-versus-NLL comparison in Tables 3 and 4 of the [December 14 PDF](../provenance/dec14/README.md). It uses the December 13–14 reproduction for both sides of each comparison. The original standard graph scores still lack identified training records.

[One-page report](output/pdf/paired-loss.pdf) · [All rates and paired differences](TABLES.md) · [Proposed manuscript text and table](paper-insert.tex) · [Seed-level evidence](pairs.csv)

## What to change in the paper

| Location | What the matched runs support |
|---|---|
| Table 3, graph coloring | Keep the claim that NLL improved mean solve rates at the specified budgets. Revise the size of the gains. For ten colors and 100 vertices, Łukasiewicz went from 53.58% to 53.92%. The PDF starts at 0%. Standard Product did not consistently outperform the other two methods. |
| Table 3, Sudoku | Qualify the claim by protocol. With hard starts, NLL reduced the mean RRN solve rate for all three methods. Gödel fell by 37.63 points and declined at every seed. Product's small mean decline changes sign when some individual seeds are omitted. |
| Table 4, Social golfers | Remove the claim that NLL degraded Product under this protocol. Its mean increased by 21.84 points, with a paired SD of 44.63. This measures repeated attempts on one fixed problem. The other Table 4 problems have no standard arm, so the claim on page 15 that NLL improved all of them is unsupported. |

If adopting the reproduction as the main evidence, use the [complete tables from this release](../provenance/TABLES.md) for both objectives and all baselines. The [insert](paper-insert.tex) gives the corresponding loss comparison. Combining the earlier graph NLL means with the reproduction's standard means would reintroduce the problem. The earlier five-color NLL runs used three layers and 3,000 epochs. Both reproduction arms used four layers and 5,000 epochs.

## What was held fixed

The [frozen plan](../receipts/paper_full_v1/neural/plan.json) and [training code](../paper_full/neural.py) cover 240 models. The comparisons use 110 of them. There are 30 training pairs for graph coloring, 15 for Sudoku and 10 for Social golfers. Each graph and Sudoku model supplies two scores, giving 100 paired split scores and 20 five-seed estimates. A second split is a repeated measurement of a trained model. We use the five training seeds as the replicates. Dedicated and Product have identical standard coloring checkpoints and count only once.

Each pair differs in the NLL flag and run name. The [checks](compare.py) match the seed, architecture, data hashes, parameter count, optimizer update count, selection rule, budget, device model and PyTorch version. All 55 pairs also have identical [initial output-layer weight hashes](heads.csv). The logs contain no hash of the entire untrained network. The trainer resets the seed before model construction. Both arms use one-hot random initial assignments for free variables and AdamW with learning rate 0.0001 and batch size 512.

| Problem | Layers | Epochs / updates | Training and selection | Evaluation |
|---|---:|---:|---|---|
| 5 colors | 4 | 5,000 / 85,000 | 8,500 / 500 graphs, permutation seed 64031 | 1,200 per split, 2,300 steps |
| 10 colors | 7 | 5,000 / 85,000 | Same split rule | 1,200 per split, 1,450 steps |
| Sudoku | 7 | 5,000 / 90,000 | 9,000 / 1,000 SATNet boards | 18,000 RRN boards, 2,000 steps. The SATNet ID score reuses selection boards. |
| Social golfers | 4 | 2,000 / 2,000 | 512 copies of one fixed problem, final checkpoint | 500 attempts on that problem, 2,000 steps |

[Graph and Sudoku training](../paper_full/phase1.py) applies the [fork's primitive loss](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/model/criterion.py#L244-L251) to each inequality. NLL replaces violation `v` with `-log(max(1e-6, 1-v))`. Both arms validate every ten epochs using ten refinements, selecting the earliest minimum of **their own** validation objective over 500 checks. All 45 validation pairs selected different epochs. This measures switching the training and selection objective together. A fixed-epoch comparison would require scoring both final checkpoints. [Social golfers](../paper_full/phase2.py) uses the transform on primitive constraints, leaves dedicated global terms unchanged and disables the transform in the discrete feasibility check.

## Robustness and limits

- On graphs, NLL won 59 of 60 seed-by-split comparisons and tied once. All 12 paired means remained positive when omitting any one seed. Each stayed positive at 500 and 1,000 refinements as well as the final budget. Some earlier differences were negative. The ten-second limit per batch of up to 64 graphs on H100 gave the same counts as the fixed limits. All graphs count in the denominator.
- Earlier [soft-start Sudoku results](earlier_sudoku.csv) improved by 2.54 points for Product, 1.91 for Łukasiewicz and 63.40 for Gödel. The two Product arms come from the same December 9 release. The December 10 Product NLL repeat matches all five checkpoint hashes, selected epochs and solved counts. We counted it once. The other two methods use standard runs from December 9 and NLL runs from December 10. The NLL release also changed the dedicated AllDifferent path. These three methods use decomposed inequalities.
- The previous studies used the fork's native training and evaluation loops with soft initial assignments. The reproduction uses custom loops with one-hot starts. The reversal alone cannot identify the cause. To isolate initialization, compare both start rules in one implementation with the same seeds, training and validation procedure, and scorer.
- All differences are descriptive. The SD is the sample standard deviation of the five within-seed differences. The omit-one range shows the minimum and maximum four-seed means after dropping each seed in turn. The range measures sensitivity to dropping a seed.

## Reproduce the audit

Run `python3 -B compare.py` here with Python 3.11 or later. It verifies the original snapshot, the runtime ledger, all pairings, the LaTeX values and the generated tables offline. Use `--write` to regenerate the CSV summaries and Markdown table. Run `tectonic --outdir output/pdf paired-loss.tex` to rebuild the PDF. The optional `python3 -B check_heads.py` verifies sizes and hashes before retaining only the output-layer fingerprints from 110 remote result records. It requires EAI access and reads no checkpoint files.

- [Summary](summary.csv) gives both rates and the paired change. Its PDF line numbers refer to the [December 14 cell map](../provenance/dec14/results.csv). PDF differences use printed means only.
- [Pairs](pairs.csv) points to [new_per_seed.csv](../receipts/paper_full_v1/new_per_seed.csv) by line number and to the [runtime evidence](../provenance/runtime_checks.csv) by tag. [Earlier Sudoku](earlier_sudoku.csv) points to [existing_per_seed.csv](../receipts/paper_full_v1/existing_per_seed.csv) in seed order. All files count headers as line 1.
- [Search budgets](budgets.csv) recomputes the comparisons from the cumulative solved counts in the 12 worker summaries at every recorded refinement limit.

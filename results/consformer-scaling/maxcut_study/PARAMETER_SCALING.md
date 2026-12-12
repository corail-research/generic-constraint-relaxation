# ConsFormer parameter scaling on the largest MaxCut graphs

## Five model sizes

Vary width while holding depth at four layers and attention at three heads. The five points span **101.19× in trainable parameters** (2.005 orders of magnitude), with a factor of approximately 3.1–3.3 between adjacent points. The third point is the current architecture.

| Hidden width | CPMpy fork trainable parameters | Upstream model with matching dimensions |
|---:|---:|---:|
| 40 | 92,407 | 92,406 |
| 72 | 295,351 | 295,350 |
| 128 | 926,471 | 926,470 |
| 232 | 3,030,391 | 3,030,390 |
| 408 | 9,350,551 | 9,350,550 |

Counts use PyTorch parameters with `requires_grad` in the pinned model constructors. Width 128 includes 925,696 trainable parameters in the Transformer blocks plus 775 elsewhere in the fork. The frozen sinusoidal position table contains another 2,097,152 values at that width. [MaxCut constructor](../receipts/maxcut_standard_nll_v1/source/model.py) · [Shared model factory](../../../cpmpy/cpmpy/consformer/model/consformer.py)

## Evaluation subset and outcomes

Use all eight instances in the authors’ largest GSET size group. G48, G49 and G50 have 3,000 vertices. G55 and G58 have 5,000, G60 and G63 have 7,000, and G70 has 10,000. This is a fixed size-based definition of difficulty. The group also had the largest aggregate gaps in the existing experiment. Report the individual graphs alongside the group score. The scope of the scaling conclusion is this group.

The largest group stays exclusively in the evaluation set. Train on the same 9,000 100-vertex graphs and select checkpoints on the same 1,000 validation graphs every ten epochs by minimum ten-step validation loss. Keep 5,000 epochs, effective training batch 512, AdamW and learning rate 0.0001. Pair data order, solver randomness, and initialization across losses within a width and implementation. Preserve each graph’s index in the original 35-graph evaluation when setting its solver seed. [Configuration, graph hashes and reusable checkpoint receipts](parameter_scaling.json)

Primary endpoint is the percentage gap between the sum of eight best-known cuts and the sum of eight achieved cuts, divided by the sum of best-known cuts. Give every graph 20 simultaneous starts and 180 seconds on one H100. Report the mean and sample SD over training seeds and the paired NLL-minus-standard difference. The graph group costs **24 minutes of timed evaluation per model**, plus setup. Training time still depends on width.

Also record best cut at common solver iteration counts and the number of iterations completed per graph in 180 seconds. This distinguishes move quality from throughput. Set the shared iteration checkpoints using validation or timing tests before scoring new widths. Existing width-128 checkpoints can supply those extra measurements via evaluation only. Measure peak memory and throughput at the width extremes before the main sweep. If the largest model needs training microbatches, accumulate gradients to the same effective batch and perform one optimizer update per 512 examples or per final partial batch.

## Replication and compute

Start after the current 30 MaxCut runs finish. For the pilot use matched seeds 1479 and 1480 at all five widths. Extend every cell to the five seeds 1479 through 1483 for paper estimates. Reuse the existing width-128 generic runs with the same training and primary evaluation protocol.

| Coverage at all five widths | Two-seed pilot, total | New pilot trainings | New trainings for five seeds, including pilot |
|---|---:|---:|---:|
| Gödel, Łukasiewicz and Product, each standard and NLL | 60 | 48 | 120 |
| Above plus dedicated fork and upstream, each standard and NLL | 100 | 88 | 220 |

The upstream standard and the experimental upstream NLL have separate labels. Compare the dedicated and CPMpy Product edge losses and gradients on identical inputs, including their loss reductions. If they are equivalent after normalization, the dedicated runs measure implementation agreement. The published reference gives context at one size only.

## Existing midpoint

These width-128 pilot values already cover the same two seeds and all eight graphs. Entries are mean gap in percent ± sample SD over the two seeds.

| Decomposition | Standard | NLL |
|---|---:|---:|
| Gödel | 1.825 ± 0.169 | 32.532 ± 0.006 |
| Łukasiewicz | 1.840 ± 0.040 | 32.396 ± 0.081 |
| Product | 1.853 ± 0.047 | 32.404 ± 0.082 |

For context, the other current width-128 fork models have 1,622,542 trainable parameters for 9×9 Sudoku (seven layers), 695,818 for 5-color graph coloring (three layers), and 1,622,799 for 10-color graph coloring (seven layers).

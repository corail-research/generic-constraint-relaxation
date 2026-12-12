# Training and evaluation checks

Verification finished on 2026-12-11 19:35 EST. All 40 GPU jobs succeeded on YUL201 under `snow.research.er`. The two studies released their GPUs. The independent CPU check ran as `94e2da5b-7286-4d10-9f23-c1b8b1edd00f`.

| Study | GPU jobs | Models | Training per model | Evaluations checked |
|---|---:|---:|---|---:|
| [Lights Out](../lights_scaling_900m_v3/REPORT.md) | 32 | 128 | 4,096 updates | 524,288 board evaluations |
| [MaxCut](../maxcut_standard_nll_v1/REPORT.md) | 8 | 30 | 5,000 epochs | 1,050 graph evaluations |

The check recomputed the SHA-256 hash of every selected checkpoint and verified that selection used the earliest minimum on the recorded validation schedule. It replayed each saved press vector against the held-out Lights Out boards and recalculated each cut from its saved partition and graph edges. It verified the stored solutions without repeating the stochastic search. The means, sample standard deviations and paired differences were also recomputed from the per-run results.

[All 158 checkpoint paths and hashes](checkpoints.csv) · [CPU audit results](audit_results.json) · [Audit code](source/lane.py) · [Job and result identifiers](source/parents.json)

## Lights Out optimization

Each row covers four objectives, standard and negative-log reductions, and two seeds. The third column counts models whose gradient norm was exactly zero before clipping on more than 90% of updates. This descriptive threshold does not exclude any model from the scores. The last column compares the selected validation loss with the separately logged loss before training.

| Configuration | Models | Over 90% zero-gradient updates | Selected at update 64 | Beat initial validation loss |
|---|---:|---:|---:|---:|
| 9M | 16 | 0 | 1 | 14 |
| 28M | 16 | 6 | 5 | 11 |
| 90M | 16 | 12 | 10 | 9 |
| 286M | 16 | 13 | 12 | 10 |
| 899M | 16 | 16 | 16 | 1 |
| 90M, 4 layers | 16 | 11 | 9 | 7 |
| 90M, 16 layers | 16 | 11 | 11 | 7 |
| 90M, original training set | 16 | 10 | 10 | 9 |

At 899M parameters, every run selected the first eligible checkpoint. Zero gradients affected 96.4% to 99.9% of updates. The study documents optimization failure under the tested schedule. It cannot establish whether well-optimized larger models would perform better. A separate startup benchmark used a fixed rate and failed. The corrected benchmark used the planned warmup. The training configurations stayed unchanged. [Startup diagnostic](../../lights_scaling/PROTOCOL.md#h100-startup-check)

The highest mean solve rate on both panels came from 9M Gödel standard. The two seeds solved 25 and 39 of 2,048 native boards and 24 and 28 of 2,048 transfer boards. That gives 1.56% ± 0.48% and 1.27% ± 0.14%, respectively. The spread is the sample standard deviation across two seeds. [Per-seed scores](../lights_scaling_900m_v3/per_seed.csv) · [Summary](../lights_scaling_900m_v3/summary.csv)

## MaxCut

All three objectives had lower mean gaps with the standard reduction in all four graph size groups, using five matched seeds. On graphs with at least 3,000 vertices, the mean gap to the best-known cuts ranged from 1.76% to 1.83% for standard and from 32.35% to 32.53% for negative log. [Paired results and sample standard deviations](../maxcut_standard_nll_v1/REPORT.md) · [Per-graph scores](../maxcut_standard_nll_v1/gset_per_graph.csv)

# MaxCut with standard and NLL losses

Updated 2026-12-12T00:31:12+00:00. 30/30 trained models have a full 35-graph evaluation.

Each of the three CPMpy relaxations uses five matched training seeds and two objectives. The primary score is the percentage gap between the group mean best-known cut and group mean achieved cut. Lower is better. The per-seed CSV also gives the mean of the graph-level percentage gaps.

The split contains 9,000 training graphs and 1,000 graphs used only for checkpoint selection. Selection minimizes each run’s ten-step validation loss every ten epochs. GSET opens after the selected checkpoint is locked. All 35 archived GSET graphs have unit weights. Each evaluation uses 20 simultaneous starts for 180 seconds on one H100.

| Worker | Scheduler | Stage | Latest epoch |
|---|---|---|---:|
| lane1 | SUCCEEDED | scored_product_standard | — |
| lane2 | SUCCEEDED | scored_product_nll | — |
| lane3 | SUCCEEDED | scored_godel_standard | — |
| lane4 | SUCCEEDED | scored_godel_nll | — |
| lane5 | SUCCEEDED | scored_lukasiewicz_standard | — |
| lane6 | SUCCEEDED | scored_lukasiewicz_nll | — |
| lane7 | SUCCEEDED | scored_lukasiewicz_standard | — |
| lane8 | SUCCEEDED | scored_lukasiewicz_nll | — |

The published ConsFormer reference below is from Table 4. The paper gives one value per group. Its Table 9 mean absolute gaps, divided by the corresponding group mean best-known cuts, reproduce all four values after rounding. [Xu et al., ICML 2025](https://proceedings.mlr.press/v267/xu25q.html)

| Source | 800 vertices | 1,000 vertices | 2,000 vertices | ≥3,000 vertices |
|---|---:|---:|---:|---:|
| Published ConsFormer gap | 0.31% | 0.34% | 0.43% | 1.27% |

Values below give the mean ± sample standard deviation across the indicated seeds. Negative paired differences favor NLL.

| Relaxation | Vertices | Standard gap (%) | NLL gap (%) | Paired NLL − standard (pp) |
|---|---|---:|---:|---:|
| godel | 800 | 0.410 ± 0.027 (n=5) | 15.652 ± 0.092 (n=5) | 15.242 ± 0.097 (n=5) |
| godel | 1,000 | 0.667 ± 0.063 (n=5) | 20.768 ± 0.117 (n=5) | 20.101 ± 0.173 (n=5) |
| godel | 2,000 | 0.811 ± 0.062 (n=5) | 22.099 ± 0.093 (n=5) | 21.288 ± 0.126 (n=5) |
| godel | ≥3,000 | 1.756 ± 0.135 (n=5) | 32.531 ± 0.069 (n=5) | 30.774 ± 0.104 (n=5) |
| lukasiewicz | 800 | 0.403 ± 0.060 (n=5) | 15.597 ± 0.070 (n=5) | 15.194 ± 0.116 (n=5) |
| lukasiewicz | 1,000 | 0.653 ± 0.064 (n=5) | 20.685 ± 0.061 (n=5) | 20.032 ± 0.092 (n=5) |
| lukasiewicz | 2,000 | 0.773 ± 0.038 (n=5) | 21.977 ± 0.051 (n=5) | 21.204 ± 0.073 (n=5) |
| lukasiewicz | ≥3,000 | 1.772 ± 0.069 (n=5) | 32.368 ± 0.067 (n=5) | 30.596 ± 0.067 (n=5) |
| product | 800 | 0.395 ± 0.027 (n=5) | 15.600 ± 0.052 (n=5) | 15.205 ± 0.063 (n=5) |
| product | 1,000 | 0.665 ± 0.049 (n=5) | 20.635 ± 0.142 (n=5) | 19.970 ± 0.147 (n=5) |
| product | 2,000 | 0.846 ± 0.074 (n=5) | 21.948 ± 0.031 (n=5) | 21.102 ± 0.091 (n=5) |
| product | ≥3,000 | 1.826 ± 0.070 (n=5) | 32.348 ± 0.070 (n=5) | 30.522 ± 0.064 (n=5) |

[Per-graph scores](gset_per_graph.csv) · [Per-seed scores](gset_per_seed.csv) · [Summary and paired differences](summary.csv) · [Scheduler and application status](observation.json) · [Run configuration](plan.json)

Paper settings are from [Xu et al., ICML 2025](https://proceedings.mlr.press/v267/xu25q.html). The test graphs and best-known reference values come from the [authors’ evaluation code](https://github.com/khalil-research/ConsFormer/blob/1479d0e1c01666d5ed395e0071a367aca536788c/analysis.py).

Checkpoints, cut assignments, and detailed evaluation records are on snow.home.leo_boisvert under `/mnt/home/generic_consformer/maxcut_losses_20261211_144240`.

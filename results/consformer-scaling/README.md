# ConsFormer scaling on Lights Out and MaxCut

Start with the [combined results and model sizes](receipts/scaling_coverage_20261212/REPORT.md). The [constructor counts](receipts/scaling_coverage_20261212/constructor_counts.csv) list trainable parameters for each architecture.

| Study | Coverage | Results | Audit |
|---|---|---|---|
| Lights Out | 128 models across five sizes and three controls, evaluated on 5×5 and 7×7 boards | [Report](receipts/lights_scaling_900m_v3/REPORT.md) · [Seed scores](receipts/lights_scaling_900m_v3/per_seed.csv) | [Checkpoint and witness checks](receipts/lights_v3_maxcut_v1_audit/REPORT.md) |
| MaxCut at width 128 | 30 models, five seeds and 35 GSET graphs | [Report](receipts/maxcut_standard_nll_v1/REPORT.md) · [Cuts](receipts/maxcut_standard_nll_v1/gset_per_graph.csv) | [Checkpoint and partition checks](receipts/lights_v3_maxcut_v1_audit/REPORT.md) |
| MaxCut width pilot | 60 models, five widths, two seeds and eight GSET graphs with 3,000–10,000 vertices | [Report](receipts/maxcut_widths_pilot_v2/REPORT.md) · [Cuts and iterations](receipts/maxcut_widths_pilot_v2/per_graph.csv) | [Audit result](receipts/maxcut_widths_pilot_v2/audit_verified.json) · [Job IDs](receipts/maxcut_widths_pilot_v2/STATUS.md) |

The pilot reused the timed scores of 12 width-128 models from the five-seed study and replayed their checkpoints for the fixed-iteration comparisons. The other 48 models were trained for the pilot. The five-seed width sweep in the dry-run files was a proposal. The width coverage CSV in the combined report directory describes the original width-128 inventory.

## Source and verification

The [Lights Out protocol](lights_scaling/PROTOCOL.md) and [MaxCut design](maxcut_study/PARAMETER_SCALING.md) accompany the experiment scripts. The runs used the ConsFormer fork at `f3a9a09f93127cec84e688b8a572641126bd6ff2`. Each study includes its plan, final worker summaries and job status records. The [coverage receipt](receipts/scaling_coverage_20261212/verified.json) records SHA-256 digests of the original CSV bytes. The [pilot audit input](receipts/maxcut_widths_pilot_v2/audit/source/audit_input.json) records the job IDs and result digests checked by the CPU audit.

The scripts preserve the original experiment workspace layout and depend on its EAI launch and monitoring helpers, registry, and remote releases. The reports and tables can be read offline. Checkpoints, datasets, saved assignments, raw logs and release archives remain outside Git. Paths under `/mnt/home` refer to the remote compute environment.

Two small patches record the changes to the pinned CPMpy source in the remote releases. [common.patch](common.patch) contains Python compatibility edits and a trainer checkpoint scheduling change shared by both studies. The MaxCut release also inherited [maxcut.patch](maxcut.patch), a Sudoku-specific loss branch. The MaxCut worker computes its edge loss in [objectives.py](maxcut_study/objectives.py). Both patches were checked against the Python files in the original releases.

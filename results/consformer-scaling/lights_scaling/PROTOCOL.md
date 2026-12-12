# Lights Out scaling experiment

## Question and benchmark

How does the quality of a ConsFormer solution change with network size, depth at a fixed parameter count, and the number of distinct training boards? The main comparison is between losses within each architecture and seed.

We chose the Lights Out family using the best mean solved percentage of any previously trained ConsFormer method at 2,048 iterations. Training directly on 5×5 boards yielded a best mean of 1.52% ± 1.25% for Product. Direct 7×7 training reached 3.42% ± 2.30%. In the earlier 5×5 to 7×7 transfer study, every loss yielded zero verified solves across five seeds. Each test has its own difficulty distribution. MaxCut reports a cut gap and is outside the solve-rate comparison.

Every model trains on 5×5 boards. The primary endpoint is the solve rate on the same 2,048 held-out 5×5 boards. The hardest panel measures transfer to the same 2,048 unseen 7×7 boards used for the earlier transfer test. We also report the mean minimum number of wrong lamps per board, including zero for solutions. This gives a measurable quantity when all methods solve zero boards.

## Architectures

All models use the Lights Out fork with two attention heads, feed-forward expansion 2, one-dimensional fixed position encodings, 0.1 dropout, 0.5 update threshold and temperature 0.1. Each token is a press decision or an observed light. CPMpy produces the attention graph and the decomposition of the local XOR constraint for each observed light. The graph is rebuilt at evaluation for the larger board.

| Configuration | Width | Layers | Trainable parameters |
|---|---:|---:|---:|
| small | 432 | 4 | 8,984,743 |
| medium | 624 | 6 | 28,091,239 |
| midpoint | 968 | 8 | 90,068,535 |
| large | 1,408 | 12 | 285,719,815 |
| largest | 2,040 | 18 | 899,431,927 |
| shallow | 1,368 | 4 | 89,913,175 |
| deep | 684 | 16 | 89,985,679 |

The first five points span 100.11× in parameters. The fourth and sixteenth layer counts in the depth comparison are paired with the eight-layer midpoint. The three counts differ by under 0.2%. The parameter count includes every parameter with `requires_grad` and excludes frozen positions. Parameter scaling is measured at fixed training exposure and fixed solver iterations. Extra layers also extend the number of neighboring graph hops available to each update.

## Losses and controls

Each architecture trains with seeds 1479 and 1480. Four formulations each run with standard and negative-log (NLL) reductions. The standard reduction averages per-lamp violations. NLL averages −log(max(1−violation, 10⁻⁶)). Dedicated parity computes the odd/even distribution directly from independent press probabilities. Gödel, Łukasiewicz, and Product use the native CPMpy decomposition with their respective t-norms for nested operations and the final equality. The dedicated objective from the prior study corresponds to dedicated NLL. Both dedicated reductions and CPMpy Product are included as an implementation control. Their soft losses and gradients agree on the double-precision preflight examples. Other methods can have different relaxed gradients for the same discrete assignment.

## Data and selection

Training has 131,072 distinct boards up to rotation and reflection. The source comprises the original 32,768 training boards and 98,304 fresh training boards. The new boards cover the 7–9 and 10+ minimum-press bands. Each board has four solutions checked independently by row chasing. The original 1,024 validation boards and both held-out panels keep their earlier hashes. The validation and test boards are excluded from training, including their symmetries. Generating solutions and difficulty labels never enter the objective or model inputs. [Input verification](../receipts/lights_scale_inputs_v1/preflight_results.json)

The additional `original_data` comparison trains the eight-layer midpoint on the original 32,768 boards. Both data conditions use the same difficulty band at every position, so the comparison changes the diversity of harder training examples. Paired models see 262,144 board presentations each. The target is 80 trainings on the joint curve, 32 additional depth controls and 16 additional data controls, 128 total.

The protocol uses 4,096 AdamW updates with an effective batch of 64, split into four microbatches of 16. The learning rate warms up linearly to 0.0001 over 128 updates. Gradient norms are clipped at 1. CUDA matrix operations use bfloat16 autocasting with full-precision model weights and loss arithmetic. The unsupervised loss averages four successive refinements. Each refinement embeds the argmax of the previous assignment as in the existing fork. Record the initial validation loss separately. Select the earliest minimum validation loss at update 64 and every 256 updates through 4,096. The validation routine reuses a fixed seed. The new optimizer schedule and data mix mean that the historic scores provide task context. The matched curves use the new protocol throughout.

Each selected checkpoint is hashed and locked before test evaluation. Each puzzle gets a single trajectory of 2,048 refinements. An independent implementation replays the best press vector and verifies every reported solution. The report gives seed-level results, means, sample standard deviations and the paired NLL-minus-standard change. With two seeds these are pilot estimates. Timing is recorded separately for training and scoring.

## H100 startup check

The [first GPU benchmark](../receipts/lights_scaling_900m_v2/benchmark_error.txt) stopped on a zero gradient at the largest size. It started at a fixed learning rate of 0.00001 and used the first training boards in file order. That learning rate is 12.8 times the first scheduled training rate. The [replacement benchmark](../receipts/lights_scaling_900m_v3/benchmark_results.json) first compared the fixed rate and the planned warmup at 899,431,927 parameters with the same seed, Product loss and batches. It then tested both size extremes with the hashed training order and the planned warmup.

| 899M Product, standard reduction | Gradient norm at step 1 | Step 2 | Step 3 |
|---|---:|---:|---:|
| File order, fixed rate | 2.119 | 0 | 0 |
| File order, warmup | 2.119 | 0.956 | 1.549 |
| Scheduled order, warmup | 0.907 | 1.501 | 2.809 |

With the fixed rate, the mean absolute gap between the two press logits rose from 0.69 to 19.07 after one update. With warmup the gap reached 1.50 on the second step. This is consistent with early saturation. The three steps establish startup behavior only. The training jobs record the cumulative number of zero-gradient updates in each progress summary and checkpoint selection record. The two releases have byte-identical training configurations. No training or test scores come from the failed benchmark.

## Execution

The independent scaling jobs can run alongside MaxCut. The 32-worker release preserves all 128 training configurations and the same hashed data as the earlier eight-worker plan. The launcher checks that the configurations agree before submission. The earlier plan submitted no GPU workers.

CPU checks cover the eight loss configurations. A single H100 then measures memory, optimizer steps and inference at both ends of the scale. The scheduler releases that GPU before training requests go out. At most 32 additional H100s run concurrently. Each set of eight jobs covers the four methods with both reductions.

| Workers | Seed | Model order per worker |
|---|---|---|
| 1–8 | 1479 | small, largest, medium, shallow |
| 9–16 | 1480 | largest, small, medium, shallow |
| 17–24 | 1479 | midpoint, large, deep, original data |
| 25–32 | 1480 | large, midpoint, deep, original data |

Each worker has a distinct remote directory and runs the four models in sequence. EAI releases the GPU when the job ends. Jobs have low priority, can be preempted, and have a 24-hour limit. An exclusive request receipt prevents duplicate submissions. The dispatcher checks progress every five minutes while the Mac is awake, logged in and connected to EAI. Submitted jobs run independently of the Mac.

The report refreshes from small status and score summaries. Model weights, generated boards, and per-board answers stay on the EAI data mount under the campaign paths recorded in the plan. [Live report](../receipts/lights_scaling_900m_v3/REPORT.md) · [Run manifest](../receipts/lights_scaling_900m_v3/plan.json) · [Training and scoring source](worker.py)

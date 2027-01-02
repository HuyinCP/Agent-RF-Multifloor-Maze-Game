# M18 · Action-Risk Reranking for Next-Step HP Loss

## Motivation & Gap Analysis

Across 1,890 saved M14 1× evaluation episodes (3 checkpoints × 630 maps),
the agent lost 91 episodes. Of those, 83 were deaths—every single one on
Levels 7–9. Level 9 alone accounted for 52 deaths and 2 timeouts out of 210
episodes. Even under D4-TTA, 69 of 76 remaining losses were deaths. Survivability
at L7–L9 is therefore a clear, measurable improvement target. Prior benchmark
logs distinguished death from timeout without attributing deaths to specific
hazard types.

Two candidate labeling schemes were evaluated during design review. Forecasting
4-step HP loss along rolled-out trajectories conflates future action choices and
provides sparse labels for rarely chosen actions. Instead, we branch on every
valid action from the exact same state for a single-step horizon. This directly
measures the immediate HP-loss contrast among candidate actions at the current
step; multi-step cumulative risk remains outside the head's scope.

M14 already combines invalid-action masking with a distributional state-value
critic. M18 adds a dedicated per-action next-step HP-loss estimator, following
safety-aware RL designs that decouple task reward from hazard risk modeling,
adapted here as a lightweight local reranker on top of the frozen maze policy.
[Recovery RL](https://arxiv.org/abs/2010.15920) · [Safe Reinforcement Learning via Shielding](https://arxiv.org/abs/1708.08611)

## Method

- **Data Collection.** Roll out all three frozen M14 checkpoints across all 240
  `L7–L9` training maps with 10% random-valid-action exploration. Whenever a
  visible hazard appears in the current observation, clone the simulator state
  and step every valid action independently for one step; label an action `1` if
  HP drops after that step.
- **Training.** A compact CNN maps the 4-frame visual stack (`64 × 9 × 9`) and
  60-dim state vector to 10 action risk probabilities, trained with masked binary
  cross-entropy over valid actions. $D_4$ augmentation rotates/reflects the
  observation and permutes both action masks and labels accordingly (noting that
  some simulator enemy tie-breakers depend on absolute direction).
- **Inference.** Keep the M14 policy weights frozen. When the newest frame
  contains a visible hazard and agent HP is at most 50%, consider valid actions
  whose policy probability is at least 25% of the greedy action's probability,
  and select the action maximizing
  `log π(a | o) − λ P(next-step HP loss | o, a)`.
  Auxiliary labels come strictly from the training simulator; inference uses only
  the agent's observation and action mask, with no lookahead simulator calls or
  expert solutions.

## Evaluation Protocol

Select `λ ∈ {0.5, 1, 2, 4}` on pooled 3-seed validation, ranking by L7–L9 wins,
fewer L7–L9 deaths, higher SPL, and smaller `λ`. The acceptance gate requires
at least one additional L7–L9 win while losing zero L1–L6 wins relative to
`λ = 0`. Both `λ` and gate status are frozen before running evaluation suites.

Every paired comparison shares the exact M14 checkpoint, map seed, and 1×
deterministic inference. We report the fixed test split, original-seed BSP and
Cave suites, and fresh-seed BSP and Cave suites. Primary metric: L7–L9 wins.
Secondary metrics: L9 wins, deaths, timeouts, loss→win vs win→loss flips, test
SPL, and action-change count. Bootstrap intervals in the saved JSON resample
maps within each level while keeping all three checkpoints paired per map.

## Results

The risk head trained on 28,588 rollout steps, yielding 25,489 hazard-visible
states and 178,401 single-step action probes (47,500 positive HP-loss labels).
Training BCE dropped from 0.5034 to 0.0794 over 10 epochs.

| Validation `λ` | L7–L9 Wins / 90 | L7–L9 Deaths | L7–L9 SPL | L1–L6 Wins Lost |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 76 | 12 | 0.8198 | 0 |
| 0.5 | 75 | 12 | 0.8110 | 0 |
| 1 | 76 | 11 | 0.8221 | 0 |
| **2** | **77** | **10** | **0.8270** | **0** |
| 4 | 76 | 11 | 0.8182 | 0 |

`λ = 2` passed the validation gate. The table below pools all three checkpoints
per suite (`M14 1× → M18`).

| Evaluation Suite | L7–L9 Wins | L7–L9 Deaths | L9 Wins | Loss → Win | Win → Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed Test | 73 → 73 / 90 | 16 → 16 | 20 → 20 / 30 | 1 | 1 |
| Original BSP | 234 → 237 / 270 | 34 → 30 | 66 → 68 / 90 | 4 | 1 |
| Original Cave | 235 → 238 / 270 | 33 → 30 | 70 → 70 / 90 | 8 | 5 |
| Fresh BSP | 222 → 226 / 270 | 41 → 37 | 60 → 63 / 90 | 6 | 2 |
| Fresh Cave | 226 → 228 / 270 | 44 → 41 | 67 → 64 / 90 | 6 | 4 |
| **Total** | **990 → 1,002 / 1,170** | **168 → 154** | **283 → 285 / 390** | **25** | **13** |

M18 added 12 L7–L9 wins (+1.03 percentage points), reduced deaths by 14, and
added 2 timeouts. Across the two fresh procedural suites, L7–L9 wins rose from
448 to 454 out of 540. Fresh Cave improved overall on L7–L9 while dropping by 3
wins on L9 specifically. Fixed-test SPL edged down from 0.9091 to 0.9080 with
the same 252/270 total wins.

M18 modified 440 actions across 12,029 hazard-and-low-HP gate activations.
Per-suite 95% bootstrap intervals for the L7–L9 win-rate delta all include or
touch 0, supporting a modest procedural-map gain with non-trivial per-suite
uncertainty and a remaining weakness on Fresh Cave L9. The `λ = 0` control
matched all 1,890 archived M14 1× episodes exactly. All unit tests passed.

## Reproduction

Run from `multi_floor_maze/`:

```bash
.venv/bin/python -m mfm.training.action_risk \
  --checkpoints outputs/champions/m14_* \
  --output-dir outputs/evals/m18_action_risk

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -m mfm.evaluation.action_risk_experiment \
  --models outputs/champions/m14_* \
  --head outputs/evals/m18_action_risk/head.pt \
  --output-dir outputs/evals/m18_action_risk --workers 10
```

`train_summary.json`, `selection.json`, `original_paired.json`, and
`fresh_paired.json` are written alongside the risk-head checkpoint, with
subdirectories recording per-map, per-seed, and per-`λ` outcomes.

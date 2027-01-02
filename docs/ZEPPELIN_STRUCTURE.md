# Zeppelin Notebook Structure — Baseline Experiments & Evaluation

## Overview

Run commands from `multi_floor_maze/`. The [Zeppelin notebook](../notebooks/RL_Ver2_ZEPLEIN_UI.zpln) lives under `notebooks/`. All `outputs/` paths below are relative to `multi_floor_maze/`.

- **Train:** Run `python -m mfm.training.experiments` (or `--only exp1_ppo` …) → saves `outputs/exp1_ppo_final.zip` … `outputs/exp5_ppo_ent02_final.zip`.
- **Evaluate:** Run `python -m mfm.evaluation.experiments` → saves `outputs/evals/exp1_ppo.json` … `outputs/evals/random.json`.
- **Zeppelin layout:** One section per experiment, followed by a final cross-model comparison section.

---

## Five Baseline Experiments

| ID | Name | Description |
|----|------|-------------|
| `exp1_ppo` | Experiment 1: PPO (default) | PPO with `gamma=0.99`, `ent_coef=0.01`, MLP `128→64` |
| `exp2_a2c` | Experiment 2: A2C | Same curriculum with A2C (faster per step than PPO) |
| `exp3_ppo_gamma095` | Experiment 3: PPO `gamma=0.95` | Shorter discount horizon (refining discounted return) |
| `exp4_ppo_smallnet` | Experiment 4: PPO Small Net | `features_dim=64`, MLP `[64, 32]` (compact capacity ablation) |
| `exp5_ppo_ent02` | Experiment 5: PPO `ent_coef=0.02` | Higher entropy bonus for stronger exploration |

+ **Random:** Untrained baseline stored at `outputs/evals/random.json`.

---

## Per-Section Layout in Zeppelin

### For Each Experiment (1..5)

1. **Markdown:** Section heading ("Experiment K: …") and brief summary of model and hyperparameters.
2. **Optional Code:** Load `outputs/expK_*.zip` to run interactive rollouts.
3. **Evaluation Loader:**
   - Load `outputs/evals/expK_*.json` (or relative path from the notebook).
   - `results`: per-level list containing `mean_reward`, `std_reward`, `success_rate`, `returns`, `terminations`, `regret`, and `mean_steps`.
4. **Required Charts (Evaluations / Comparisons):**
   - **Expected return:** Per-level bar chart (`x = level`, `y = mean_reward`), optionally with `std_reward` error bars.
   - **Return line graph:** Episode index (`1..100` per level) vs return, either 9 curves (one per level) or concatenated sequentially across levels.
   - **Histogram / distribution:** Distribution of `returns` across all 9 levels (or per level), titled "Reward Distribution".
   - **Regret line graph:** Per-level `regret` from JSON (or per-episode `max_theoretical - return`).
   - **Termination counts:** Per-level stacked bar chart of `win` / `timeout` / `death` from `terminations`.

### Final Section: Cross-Model Comparison

1. **Markdown:** "Model Comparison".
2. **Code:** Load all `outputs/evals/exp1_ppo.json` … `random.json`.
3. **Summary Table:**
   - Columns: model (`exp1_ppo`, `exp2_a2c`, …, `random`).
   - Rows: `overall_mean_reward`, `overall_success_rate`, and per-level `mean_reward` / `success_rate`.
4. **Comparison Plots:**
   - Grouped bar chart: win rate by level across all models.
   - Grouped bar chart: mean reward by level across all models.
   - Optional overlaid or side-by-side return distribution histograms.

---

## Evaluation JSON Schema (`outputs/evals/<exp_id>.json`)

```json
{
  "experiment_id": "exp1_ppo",
  "label": "exp1_ppo",
  "n_maps_per_level": 100,
  "seed_base": 20000,
  "results": [
    {
      "level": 1,
      "name": "Crawl",
      "n_maps": 100,
      "mean_reward": 26.13,
      "std_reward": 0.64,
      "success_rate": 1.0,
      "mean_steps": 45.2,
      "returns": [26.1, 25.9, ...],
      "terminations": { "win": 100, "timeout": 0, "death": 0 },
      "steps": [4, 5, ...],
      "regret": 0.0,
      "mean_max_theoretical": 28.5
    }
  ],
  "overall_mean_reward": 15.2,
  "overall_success_rate": 0.65
}
```

- **Expected return** = per-level `mean_reward` (bar chart).
- **Return line graph** = `returns` flattened across levels or plotted per level.
- **Histogram** = histogram of `returns` across levels.
- **Regret line** = per-level `regret` (or per-episode `max_theoretical - return`).
- **Termination counts** = stacked bars from `terminations.win`, `terminations.timeout`, and `terminations.death`.

---

## Recommended Zeppelin Notebook Order

1. Existing introduction (overview, demo, theory, map generation, …).
2. **Experiment 1: PPO** — description + JSON loader + 5 charts.
3. **Experiment 2: A2C** — same structure.
4. **Experiment 3: PPO `gamma=0.95`** — same structure.
5. **Experiment 4: PPO Small Net** — same structure.
6. **Experiment 5: PPO `ent_coef=0.02`** — same structure.
7. **All-Model Comparison** — summary table + grouped win-rate / reward bar charts + optional distribution comparison.

Once all 5 models finish training and `python -m mfm.evaluation.experiments` completes, pasting the JSON reader and plotting cells into each section populates the full evaluation suite.

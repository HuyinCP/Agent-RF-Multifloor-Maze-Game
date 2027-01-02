# Comprehensive Experiment Report — Multi-Floor Maze RL (Steps 8–12 & M1–M17 + D4-TTA)

This report summarizes the full diagnosis, network architecture design, review of **26 RL papers (2018–2025)**, multi-seed training across a 4-GPU cluster (Waves 1–8), and unified evaluation of **74 benchmark runs (41 method groups)** on **Multi-Floor Maze** (9 progressively harder levels: 1–3 floors, keys, locked doors, stairs, traps, patrol/chaser/sniper enemies, and projectiles).

Every model is evaluated on the same **3 independent benchmark suites (630 unseen maps)**:
1. **`maze_v1:test`** — **90 maps** (10 maps/level × 9 levels) strictly separated by `layout_id`, paired with exact BFS shortest paths to measure **SPL** (*Success weighted by Path Length*) and `step_ratio`.
2. **Unseen BSP** — **270 maps** (30 maps/level × 9 levels) procedurally generated via BSP with disjoint seeds (`20000+`).
3. **OOD Cellular Automata Caves** — **270 maps** (30 maps/level × 9 levels) generated via organic cave topology (`cellular_automata.py`), testing out-of-distribution structural generalization.

> **Evaluation Integrity:** All tables, charts, and architecture diagrams separate two training regimes:
> - **Pure RL from Scratch (`Seq/Mixed/ALP-GMM`, `M1`–`M9`, `M10a`, `M11`–`M17`, and `D4-TTA`):** 0 expert demonstrations or external solver paths.
> - **Imitation-Bootstrapped RL (`M10b`):** Warm-started with Behavioral Cloning **strictly on the `train` split** (with 8× $D_4$ augmentation, zero `validation`/`test` leakage), followed by `MaskablePPO` fine-tuning.

---

## 1. Roadmap Summary (Steps 1–12 & Wave 8 SOTA)

| Phase | Scope | Status | Key Outcome |
|---|---|---|---|
| 1–7 | Game rules, BSP, validator/solver, `maze_v1`, viewer, `MazeEnv` | Done | 900/900 maps replay to victory; 720 train / 90 val / 90 test with disjoint `layout_id` |
| 8 | Single-map diagnostics & reward fixes | Done | Eliminated Dash reward hacking (unclipped potential shaping) + 12-run sweep locking `timeout = -5.0`; solved `L07_S0022` in **17/17 optimal steps** |
| 9 | Baseline PPO, A2C & variants (multi-seed) | Done | `Seq PPO`: `18.1% ± 1.4%`, `Seq A2C`: `20.0% ± 4.2%` — isolated spatial blindness of `AdaptiveAvgPool2d(1)` |
| 10 | Unified benchmark & publication figures | Done | `mfm.evaluation.benchmark` + **74 JSON logs** per `scenario_id` + **8 charts** + **7 architecture diagrams** (SVG/PNG) |
| 11 | Curriculum strategies (`Mixed`, `ALP-GMM`, `Rehearsal`, `PLR`, `ZPD`) | Done | `Mixed` (`25.6%`) > `ALP-GMM` (`15.9%`) on legacy CNN; combining spatial backbones + `ZPD` + `ExIt-SIL` lifted Pure RL from `18.1%` to `85.0%` (Wave 7 + TTA) |
| 12 | Data scaling (`20/40/80`) & OOD Cellular Automata | Done | With 8× $D_4$, `80 maps/level` saturates generalization; virtually `0%` gap across `maze_v1:test`, `Unseen BSP`, and `OOD Cave` |
| Waves 2–7 | 20 foundational RL papers (`M1`–`M13` & `D4-TTA`) | Done | **Pure RL reached `85.0% ± 1.7%` Test / `87.8%` BSP / `85.7%` OOD** (`M13-DRC + D4-TTA`); **BC+RL (`M10b`) reached `98.5% ± 1.4%` Test** (peak `100.0%`, `SPL 0.920`) |
| **Wave 8** | **6 SOTA 2024–2025 papers (`M14`–`M17`, 100% Pure RL from scratch)** | Done | **`M14` (`SPO + HL-Gauss + DRC + D4-8× ExIt-SIL + EMA`)** reached **`93.3% ± 2.4%` Test** (1× eval) and **`94.1% ± 4.3%` Test / `96.5% ± 0.6%` BSP / `96.0% ± 1.4%` OOD** with `D4-TTA` — peaking at **`m14_spo_drc_tta_s0 = 100.0% (90/90)` Test · `SPL = 0.982`** (exceeding `BC+RL` peak `SPL 0.938`!) · **`97.4%` BSP · `97.8%` OOD** with **0 demonstrations**. Value-based **`M16` (`PQN+BTR`)** peaked at **`97.8%` Test** (`s0`) without a target network or replay buffer. |

---

## 2. Step 8 Diagnostics & Root Causes Resolved

1. **Dash approach-reward hacking:** Clipping `np.clip(dist_old - dist_new, -1, 1)` let agents Dash 2 tiles away (`-1.0` penalty) and walk 2 tiles back (`+2.0` reward) to farm unbounded positive return (`+5.40` while timing out). Removing the clip restored exact potential-based shaping $\Phi(s')-\Phi(s)$ (Ng et al., ICML 1999) and completely eliminated reward farming.
2. **Timeout penalty calibration:** A 12-run sweep on `L05_S0000` and `L07_S0022` showed `timeout = -18.0` inflated `VecNormalize` variance and hurt L5, while `timeout = 0.0` slowed L7 convergence. Setting **`timeout = -5.0`** prevented stalling without destabilizing reward scaling, solving `L07_S0022` at **100% win rate in 17/17 optimal steps (`+25.86`)**.
3. **Why all 9 Wave 1 baselines stalled at L1–L2:** The legacy CNN (`SmallDictExtractor`) used `AdaptiveAvgPool2d(1)`, erasing relative wall geometry around the agent. On unseen test maps, `Seq PPO` collided into walls on **`79%` of steps (`stationary_ratio = 0.79`)**, ending `61/90` episodes in timeout with **`0%` floor transitions**.

---

## 3. Unified Experimental Results (74 Runs, 41 Groups)

Theoretical foundations from **26 RL papers (2018–2025)** for `M1`–`M17` and `D4-TTA` are detailed in [LITERATURE_AND_METHODS.md](LITERATURE_AND_METHODS.md). Merged benchmark data lives in [summary.json](../multi_floor_maze/outputs/evals/final_unified_benchmark/summary.json).

![Overall comparison across four metrics](figures/charts/fig1_overall_comparison.png)

### Table 1 — Unified Benchmark Across 3 Evaluation Suites (630 Maps per Model)

| Method Group | Regime | Seeds | `maze_v1:test` (90) | Test SPL | Raw Return | Unseen BSP (270) | OOD Cave (270) |
|---|---|---:|---:|---:|---:|---:|---:|
| `random` | Baseline | 1 | 5.6% | 0.009 | -22.92 | 5.6% | 14.1% |
| `exp5_ent02` (legacy CNN) | Pure RL | 1 | 13.3% | 0.089 | -20.48 | 11.9% | 26.7% |
| `alp_gmm_ppo` (legacy CNN, Step 11) | Pure RL | 3 | 15.9% ± 6.2% | 0.110 ± 0.056 | -10.09 | 14.3% ± 3.5% | 23.2% ± 7.0% |
| `exp4_smallnet` (legacy CNN) | Pure RL | 1 | 16.7% | 0.120 | -20.76 | 16.7% | 31.1% |
| `seq_ppo` (legacy CNN, Step 9) | Pure RL | 3 | 18.1% ± 1.4% | 0.144 ± 0.011 | -20.21 | 14.3% ± 0.8% | 27.5% ± 2.6% |
| `seq_a2c` (legacy CNN, Step 9) | Pure RL | 3 | 20.0% ± 4.2% | 0.145 ± 0.022 | -18.30 | 15.3% ± 2.6% | 29.0% ± 1.4% |
| `exp3_gamma095` (legacy CNN) | Pure RL | 1 | 20.0% | 0.142 | -18.76 | 10.7% | 27.8% |
| `mixed_ppo` (legacy CNN, Step 11) | Pure RL | 3 | 25.6% ± 1.6% | 0.182 ± 0.053 | -4.19 | 20.7% ± 4.1% | 30.6% ± 2.5% |
| `M2: Maskable + Coord + PLR` | Pure RL | 1 | 43.3% | 0.371 | +3.99 | 44.1% | 45.2% |
| `M7: BeBold + Coord + Mask` | Pure RL | 1 | 52.2% | 0.462 | +2.06 | 61.9% | 65.9% |
| `M1: CoordSpatial + Rehearsal` | Pure RL | 1 | 55.6% | 0.531 | +1.86 | 53.0% | 63.7% |
| `M5: SimBa + Decoupled + Mask` | Pure RL | 1 | 55.6% | 0.478 | +5.52 | 58.9% | 65.6% |
| `M3: Maskable + Coord + Rehearsal` | Pure RL | 1 | 58.9% | 0.531 | +3.96 | 60.0% | 65.6% |
| `M4: Relational MHSA + Mask` | Pure RL | 1 | 58.9% | 0.507 | +6.98 | 59.6% | 62.2% |
| `M6: FS4 + D4(8×) + Coord + Mask` | Pure RL | 1 | 58.9% | 0.473 | +4.57 | 56.7% | 64.4% |
| `M8: RecurrentPPO (LSTM)` | Pure RL | 1 | 58.9% | 0.503 | +1.57 | 51.5% | 58.5% |
| `M9: DRC Planning (T=5) + D4 + Decoupled` | Pure RL | 1 | 64.4% | 0.569 | +7.56 | 65.2% | 68.5% |
| `M12: FullReach + StratSIL (SimBa)` | Pure RL | 1 | 66.7% | 0.512 | +8.72 | 68.5% | 69.3% |
| `M11: StratSIL + EnemyMask (DRC)` | Pure RL | 1 | 68.9% | 0.589 | +10.59 | 74.8% | 74.4% |
| `M11: StratSIL + EnemyMask (SimBa)` | Pure RL | 2 | 70.6% ± 5.0% | 0.569 ± 0.024 | +10.11 | 71.1% ± 2.6% | 69.4% ± 0.2% |
| `M10a: ZPD + SIL + FS4 (SimBa)` | Pure RL | 1 | 72.2% | 0.573 | +9.73 | 71.5% | 70.4% |
| `M12: FullReach + StratSIL (DRC)` | Pure RL | 1 | 73.3% | 0.588 | +14.31 | 73.0% | 72.2% |
| `M13: ExIt-SIL + Cosine LR (SimBa)` | Pure RL | 3 | 73.3% ± 0.9% | 0.648 ± 0.021 | +11.50 | 77.7% ± 1.7% | 75.7% ± 3.6% |
| `M10a: ZPD + SIL + FS4 (DRC)` | Pure RL | 3 | 73.7% ± 3.2% | 0.611 ± 0.030 | +12.12 | 74.4% ± 1.8% | 73.6% ± 2.7% |
| `M13: ExIt-SIL + Cosine LR (DRC)` | Pure RL | 2 | 75.0% ± 2.8% | 0.661 ± 0.028 | +13.15 | 80.0% ± 0.4% | 76.7% ± 1.9% |
| `M13: ExIt-SIL (SimBa) + D4-TTA` | Pure RL | 3 | 82.2% ± 1.8% | 0.778 ± 0.023 | +17.31 | 86.8% ± 1.0% | 84.9% ± 0.7% |
| `M13: ExIt-SIL (DRC) + D4-TTA` | Pure RL | 2 | 85.0% ± 1.7% *(peak 86.7%)* | 0.771 ± 0.005 | +18.91 | 87.8% ± 0.0% | 85.7% ± 0.6% |
| `M16: PQN-BTR + HL-Gauss Q(λ)` | **Pure RL (TD)** | 4 | 85.0% ± 9.3% *(peak **97.8%**)* | 0.671 ± 0.151 *(peak 0.920)* | +19.36 | 87.4% ± 7.4% *(peak 97.4%)* | 84.4% ± 9.1% *(peak 94.4%)* |
| `M16: PQN-BTR + D4-TTA` | **Pure RL (TD)** | 4 | 86.7% ± 8.6% *(peak 95.6%)* | 0.694 ± 0.144 | +20.70 | 87.1% ± 8.6% *(peak 97.4%)* | 85.6% ± 9.2% *(peak 95.6%)* |
| `M17: DRC-GRU + SPO + HL-Gauss` | **Pure RL (Rec.)** | 2 | 88.9% ± 0.0% | 0.871 ± 0.004 | +21.59 | 93.7% ± 1.9% *(peak 95.6%)* | 93.7% ± 0.7% *(peak 94.4%)* |
| `M17: DRC-GRU + D4-TTA` | **Pure RL (Rec.)** | 2 | 88.3% ± 0.6% | 0.865 ± 0.001 | +21.24 | 93.5% ± 0.2% | 94.3% ± 0.2% |
| `M15: SimBaV2 + SPO + HL-Gauss` | **Pure RL** | 2 | 91.7% ± 0.6% *(peak 92.2%)* | 0.903 ± 0.002 | +22.84 | 94.3% ± 0.9% *(peak 95.2%)* | 93.1% ± 0.9% *(peak 94.1%)* |
| `M15: SimBaV2 + D4-TTA` | **Pure RL** | 2 | 90.6% ± 0.6% | 0.895 ± 0.005 | +22.41 | 94.3% ± 0.2% | 94.4% ± 0.4% |
| **`M14: SPO + HL-Gauss + DRC (1×)`** | **Pure RL SOTA** | 3 | **93.3% ± 2.4%** *(peak **96.7%**)* | **0.909 ± 0.014** *(peak 0.924)* | **+24.43** | **95.4% ± 1.1%** *(peak 96.7%)* | **95.6% ± 1.3%** *(peak 97.4%)* |
| **`M14: SPO + HL-Gauss + D4-TTA`** | **Pure RL Champion** | 3 | **94.1% ± 4.3%** *(peak **100.0%**)* | **0.926 ± 0.041** *(peak **0.982**)* | **+25.07** | **96.5% ± 0.6%** *(peak **97.4%**)* | **96.0% ± 1.4%** *(peak **97.8%**)* |
| `M10b: BC-only (train demos, D4 8×)` | Imitation | 1 | 96.7% | 0.902 | +28.73 | 93.3% | 97.0% |
| **`M10b: BC (train) + RL (DRC Planning)`** | **Imitation + RL** | 3 | **98.5% ± 1.4%** *(peak **100.0%**)* | **0.920 ± 0.013** *(peak 0.938)* | **+31.12** | **98.8% ± 0.6%** *(peak **99.6%**)* | **98.5% ± 0.5%** *(peak **98.9%**)* |

---

## 4. Pure RL Ablation & Learning Curves

![Pure RL component ablation from 18.1% to 94.1%](figures/charts/fig2_pure_rl_ablation.png)

![Two-panel validation learning curves (Waves 1–7 and Wave 8 SOTA)](figures/charts/fig3_learning_curves.png)

### Key Architectural & Algorithmic Leaps (18.1% → 94.1%, Peak 100.0% · SPL 0.982)

1. **Leap 1 (`18.1% → 58.9%` — Spatial Coordinates & Action Masking, `M1`–`M8`):**
   - Replacing `AdaptiveAvgPool2d(1)` with `CoordSpatialExtractor` (`IMPALA + CoordConv + 3×3/center/max`) cut `stationary_ratio` from `0.79 → 0.07` and unlocked `L4–L6` (`M1`: `55.6%`).
   - Adding `MaskablePPO` (`M3`: `58.9%` Test / `60.0%` BSP) eliminated invalid local actions.
2. **Leap 2 (`58.9% → 64.4%` — Iterative Planning `DRC T=5`, `M9`):**
   - Weight-tied residual planning convolutions (`DeepPlanningConvExtractor`, `T=5` ticks) + $D_4$ symmetry + decoupled Actor/Critic outperformed every `M1`–`M8` variant (including Relational MHSA, SimBa, and LSTM).
3. **Leap 3 (`64.4% → 85.0%` — `ZPD` + `ExIt-SIL` + `D4-TTA`, `M10a`–`M13`):**
   - `ZPD` prevented frontier collapse, and **M13 (`ExIt-SIL`)** distilled the shortest self-discovered winning trajectory per training `scenario_id` (`693–706/720` training maps solved from scratch) with global cosine LR decay (`75.0%` Test / `80.0%` BSP). Adding **`D4-TTA`** boosted `M13-DRC` by **`+10.0%`** to **`85.0%` Test / `87.8%` BSP / `85.7%` OOD**.
4. **Leap 4 (`85.0% → 94.1%` Mean, Peak `100.0%` 90/90 & `SPL = 0.982` — Wave 8 SOTA `M14`–`M17`):**
   - **Replacing MSE Critic & `VecNormalize`:** A **51-bin Symlog HL-Gauss categorical critic** (Farebrother et al., ICML 2024; DreamerV3, Nature 2025) cleanly captures bimodal return distributions (`-18` death vs `+25` win).
   - **SPO + 1% Masked Unimix + Polyak EMA ($\tau=0.92$) + On-GPU $D_4$-8× `ExIt-SIL`:** Every rare `L7–L9` win is augmented 8× on GPU during self-distillation, yielding consistent convergence across **7/7 SPO seeds** (`M14` ×3, `M15` ×2, `M17` ×2: `88.9%–96.7%` Test with zero collapsed seeds).
   - **Impact of `D4-TTA` (Fig. 6):** Because `M13` distilled single-orientation wins, `D4-TTA` delivered `+7.8% to +10.0%`. Because `M14`–`M17` already distill with $D_4$-8× on GPU, 1× models are already near-equivariant, yet `D4-TTA` still improved **`M14`** across all 3 suites (`93.3% → 94.1%` Test, `95.4% → 96.5%` BSP, `95.6% → 96.0%` OOD), taking **`m14_spo_drc_tta_s0`** to **`90/90 = 100.0%` Test**, 0 deaths, 0 timeouts, and **`SPL = 0.982`**.
   - **Policy-Gradient (`M14`/`M15`/`M17`) vs Value-Based TD (`M16: PQN+BTR`):** `M16` shows target-free, replay-free parallel $Q(\lambda)$ can reach **`97.8%` Test** (`s0`, `98.9%` validation, `720/720` train maps solved) and **`94.4%` Test** (`s2+TTA`), though with higher cross-seed variance (`±9.3%`) than SPO (`M14: ±2.4%`, `M15: ±0.6%`, `M17: ±0.0%`).
   - **Outperforming Walk-Only BFS (`step_ratio = 0.81×–0.90×`):** The `maze_v1` BFS witness only walks 1 tile/step, whereas `M14`, `M15`, and `M17` discover safe 2-tile **Dash** shortcuts through corridors and past enemies, cutting mean path length by `15%–19%` relative to BFS and lifting `M14 + D4-TTA` to **mean Test `SPL = 0.926` (peak `0.982`) — exceeding `M10b` Imitation + RL (`0.920`, peak `0.938`)**.

![Effect of 8-fold D4-TTA before and after test-time augmentation](figures/charts/fig6_d4tta_comparison.png)

---

## 5. Per-Level Breakdown (`L1–L9`), Radar & Wave 8 Telemetry

| Test Split (`maze_v1:test`, 90 Maps) | OOD Cellular Automata Caves (270 Maps) |
|---|---|
| ![Per-level heatmap on maze_v1:test](figures/charts/fig4a_heatmap_test.png) | ![Per-level heatmap on OOD Cellular Automata](figures/charts/fig4b_heatmap_ood_ca.png) |

![Six-axis radar comparison across milestone methods](figures/charts/fig5_multiaxis_radar.png)

### Table 2 — Per-Seed Telemetry on `maze_v1:test` (90 Maps)

| Representative Run | Win / Death / Timeout | Test Win | SPL | Step Ratio | Stationary | Key / Door / Floor | L7 / L8 / L9 (Test) | BSP / OOD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `seq_ppo_s0` | 16 / 13 / 61 | 17.8% | 0.136 | 1.87× | 0.79 | 11% / 1% / 0% | 0% / 0% / 0% | 14.3% / 27.5% |
| `m3_maskable_coord_rehearsal_s0` | 53 / 26 / 11 | 58.9% | 0.531 | 1.11× | 0.04 | 34% / 26% / 33% | 10% / 0% / 0% | 60.0% / 65.6% |
| `m13_pure_exitsil_drc_s0` | 70 / 16 / 4 | 77.8% | 0.689 | 1.15× | 0.09 | 40% / 36% / 47% | 70% / 30% / 20% | 80.4% / 74.8% |
| `m13_drc_tta_s1` | 78 / 12 / 0 | 86.7% | 0.775 | 1.09× | 0.08 | 43% / 41% / 52% | 80% / 60% / 40% | 87.8% / 85.2% |
| `m16_pqn_btr_s0` (TD peak) | 88 / 0 / 2 | **97.8%** | 0.920 | 1.08× | 0.02 | 44% / 44% / 53% | 100% / 90% / 100% | 97.4% / 94.4% |
| `m16_pqn_btr_s1 / s2 / s3` | 69·81·68 wins | 76.7·90.0·75.6% | 0.55–0.66 | 1.44–1.54× | 0.03 | 40–43% / 33–40% / 43–50% | 50–80% / 30–100% / 10–30% | 80–92% / 74–93% |
| `m17_drc_gru_s0 / s1` | 80/10/0 · 80/9/1 | 88.9% / 88.9% | 0.868 / 0.875 | 0.84× / 0.82× | 0.00–0.01 | 44% / 41–42% / 51–52% | 90–100% / 60–70% / 40% | 95.6·91.9% / 93.0·94.4% |
| `m15_simbav2_s0 / s1` | 83/6/1 · 82/8/0 | 92.2% / 91.1% | 0.904 / 0.901 | 0.83× / 0.80× | 0.00–0.01 | 43–44% / 43% / 51–53% | 100% / 80–90% / 40% | 93.3·95.2% / 94.1·92.2% |
| `m14_spo_drc_s0 / s1 / s2` (1×) | 87/2/1 · 83/6/1 · 82/8/0 | 96.7·92.2·91.1% | 0.924·0.914·0.890 | 0.81–0.90× | 0.01 | 44% / 41–44% / 52–56% | 90–100% / 80–90% / 50–90% | 96.7·95.6·94.1% / 97.4·94.8·94.4% |
| **`m14_spo_drc_tta_s0`** (Pure RL) | **90 / 0 / 0** | **100.0%** | **0.982** | **0.83×** | **0.01** | **44% / 44% / 56%** | **100% / 100% / 100%** | **97.4% / 97.8%** |
| `m14_spo_drc_tta_s1 / s2` | 83/7/0 · 81/9/0 | 92.2% / 90.0% | 0.908 / 0.886 | 0.81× / 0.82× | 0.00–0.01 | 44% / 41–43% / 53–56% | 90% / 60–90% / 50–60% | 96.3·95.9% / 94.4·95.9% |
| **`m10b_bc_rl_s0 / s1 / s2`** (BC+RL) | **87/0/3 · 89/0/1 · 90/0/0** | **96.7·98.9·100.0%** | 0.915·0.908·0.938 | 1.07–1.16× | 0.02–0.03 | 44% / 44% / 54–56% | 100% / 93% / 100% | 98.8% / 98.5% |

- On **OOD Cellular Automata Caves (270 maps, Fig. 4b)**, **`M14 + D4-TTA`** achieves **`99%–100%`** across `L1–L6`, **`92%`** on `L7`, **`93%`** on `L8`, and **`80%`** on `L9` (`96.0%` mean across all 9 levels, within `2.5%` of `M10b` Imitation+RL despite learning 100% from scratch).

---

## 6. Network Architectures & Algorithmic Pipelines (Vector SVG + 300 DPI PNG)

All diagrams are exported as [vector SVGs and 300 DPI PNGs](figures/architectures/) styled after `figures4papers` and `CV-RL`. All maze views, CNN/CoordSpatial feature maps, 4-head attention maps, SimBa/SimBaV2 feature norms and hyperspherical trajectory, 5 DRC planning ticks, LSTM/GRU hidden memories, HL-Gauss/Q distributions, and BFS training routes are extracted directly from real `best` checkpoint rollouts on `L09_S0009` (`mfm.evaluation.arch_samples`); only the six curriculum bar histograms in Diagram 7 are schematic.

1. **Global CNN baseline vs CoordSpatial + action masking**
   ![Baseline vs CoordSpatial](figures/architectures/arch01_baseline_vs_coordspatial.png)
2. **Relational self-attention and RecurrentPPO (Actor & Critic LSTM)**
   ![Relational MHSA and LSTM](figures/architectures/arch02_relational_mhsa_and_lstm.png)
3. **Residual SimBa vs hyperspherical SimBaV2**
   ![SimBa vs SimBaV2](figures/architectures/arch03_simba_vs_simbav2.png)
4. **Iterative DRC planning (`T=5`) and recurrent DRC-GRU**
   ![DRC Planning and DRC-GRU](figures/architectures/arch04_drc_planning_and_gru.png)
5. **SPO, HL-Gauss critic, ExIt-SIL, and `D4-TTA` inference**
   ![M14 SPO HL-Gauss ExIt-SIL](figures/architectures/arch05_sota_spo_hlgauss_exitsil.png)
6. **PQN-BTR, Munchausen reward, distributional Q head, and ExIt-Q**
   ![M16 PQN BTR Pipeline](figures/architectures/arch06_sota_pqn_btr_pipeline.png)
7. **Behavioral Cloning (train-only), MaskablePPO, and six curriculum samplers**
   ![BC-RL and Curricula](figures/architectures/arch07_bc_rl_and_curricula.png)

Visual layout references: [DeepSeekMath, Fig. 4](https://arxiv.org/html/2402.03300#S4.F4), [SimBaV2 Architecture](https://davian-robotics.github.io/SimbaV2/index.html), [Interpreting Emergent Planning, Fig. 1](https://tuphs28.github.io/projects/interpplanning/), [CV-RL](https://github.com/JoshuaWenHIT/CV-RL), and [figures4papers](https://github.com/ChenLiu-1996/figures4papers).

---

## 7. Step 12 — Data Scaling (`20` vs `40` vs `80`) & OOD Generalization

![Data scaling curve: 20 vs 40 vs 80 training maps per level](figures/charts/fig7_data_scaling.png)

| Train Maps / Level (`maze_v1`) | Pure RL (`M10a DRC`) Test | Pure RL OOD Cave | `BC + RL` (`M10b DRC`) Test | `BC + RL` Unseen BSP | `BC + RL` OOD Cave |
|---:|---:|---:|---:|---:|---:|
| **20** (180 total) | 71.1% | 74.8% | 93.3% | 95.6% | 98.5% |
| **40** (360 total) | 67.8% | 71.1% | 97.8% | 95.9% | 96.7% |
| **80** (720 total) | **73.7%** *(M14: 94.1%)* | **73.6%** *(M14: 96.0%)* | **98.5%** | **98.8%** | **98.5%** |

**Is `maze_v1` large enough?**
- **Yes — 80 training maps per level suffice for strong generalization.** With 8× dihedral $D_4$ symmetry, 720 training maps yield 5,760 isomorphic layouts; even **100% Pure RL (`M14 + D4-TTA`)** reaches **`96.5%` Unseen BSP** and **`96.0%` OOD Cave**.
- **Zero OOD drop:** Moving from rectangular BSP rooms to organic **Cellular Automata** caves preserves or improves win rate for both **`M14 + D4-TTA`** (`94.1%` Test → **`96.0%` OOD Cave**) and **`M10b`** (`98.5%` Test → `98.5%` OOD Cave), confirming the learned policy implements general local navigation, key–door sequencing, and hazard avoidance rather than layout memorization.

---

## 8. Champion Checkpoints & Reproduction Commands

The local store holds **74 evaluation JSONs** and **30 policy checkpoints** spanning `M1–M17` (plus the separate `M18` action-risk head).
- **Master benchmark JSON (74 runs / 41 groups):** [`summary.json`](../multi_floor_maze/outputs/evals/final_unified_benchmark/summary.json)
- [Checkpoint index by method and seed](CHECKPOINTS.md)

Architecture diagrams render directly with `matplotlib` from cached checkpoint activations in `outputs/figure_samples/arch_samples.npz` (pass `--refresh` to replay all `best` checkpoints on `L09_S0009`).

```bash
cd multi_floor_maze

# 1. Organize checkpoint aliases and evaluate M14 with 8-fold D4-TTA
python -m mfm.models.organize_checkpoints
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mfm.evaluation.benchmark \
  --dataset maze_v1 --split test --procedural-maps 30 --ood-ca-maps 30 --d4-tta \
  --models m14

# 2. Merge all benchmark JSONs and regenerate all 8 charts + 7 architecture diagrams
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mfm.evaluation.merge_benchmarks
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mfm.evaluation.generate_paper_charts
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mfm.evaluation.generate_arch_diagrams

# 3. Run the full unit test suite
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -q
```

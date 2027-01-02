# Multi-Floor Maze RL

Training reinforcement learning agents to navigate multi-floor mazes from partial local observations, evaluated across fixed test maps, unseen BSP maps, and out-of-distribution (OOD) cellular automata caves.

[Experiment Report](docs/EXPERIMENT_REPORT.md) · [M18 Action Risk](docs/M18_ACTION_RISK_EXPERIMENT.md) · [Literature & Methods](docs/LITERATURE_AND_METHODS.md) · [Checkpoints](docs/CHECKPOINTS.md)

![Overall win rate and SPL comparison](docs/figures/charts/fig1_overall_comparison.png)

## Architectures (Ascending Performance)

1. **Global CNN & CoordSpatial**

![Baseline CNN and CoordSpatial](docs/figures/architectures/arch01_baseline_vs_coordspatial.png)

2. **Relational Self-Attention & LSTM**

![Relational self-attention and LSTM](docs/figures/architectures/arch02_relational_mhsa_and_lstm.png)

3. **PQN-BTR & Distributional Q**

![PQN-BTR and distributional Q](docs/figures/architectures/arch06_sota_pqn_btr_pipeline.png)

4. **DRC Planning & DRC-GRU**

![DRC planning and DRC-GRU](docs/figures/architectures/arch04_drc_planning_and_gru.png)

5. **SimBa & SimBaV2**

![SimBa and SimBaV2](docs/figures/architectures/arch03_simba_vs_simbav2.png)

6. **SPO + HL-Gauss + DRC + ExIt-SIL**

![SPO with HL-Gauss, DRC, and ExIt-SIL](docs/figures/architectures/arch05_sota_spo_hlgauss_exitsil.png)

7. **Behavioral Cloning + MaskablePPO & Curriculum**

![Behavioral Cloning, MaskablePPO, and curricula](docs/figures/architectures/arch07_bc_rl_and_curricula.png)

[Vector SVGs](docs/figures/architectures/)

## Results

**Pure RL Ablation**

![Pure RL component ablation](docs/figures/charts/fig2_pure_rl_ablation.png)

**Validation Learning Curves**

![Validation learning curves](docs/figures/charts/fig3_learning_curves.png)

**Per-Level Win Rate — Test**

![Per-level win rate heatmap on test split](docs/figures/charts/fig4a_heatmap_test.png)

**Per-Level Win Rate — OOD Caves**

![Per-level win rate heatmap on OOD caves](docs/figures/charts/fig4b_heatmap_ood_ca.png)

**Multi-Axis Comparison (Radar)**

![Multi-axis radar comparison](docs/figures/charts/fig5_multiaxis_radar.png)

**Effect of D4-TTA**

![D4 test-time augmentation comparison](docs/figures/charts/fig6_d4tta_comparison.png)

**Training Data Scaling (20 / 40 / 80 Maps per Level)**

![Training data scaling](docs/figures/charts/fig7_data_scaling.png)

## Level 9 Agent Rollouts

All GIFs below run on the same test scenario `L09_S0009` (~2.6 FPS; [rollout log](docs/figures/demos/rollouts.json) · [CC0 sprites](multi_floor_maze/mfm/rendering/assets/LICENSES.md)) · [M18 intervention example on L09_S0035](docs/figures/demos/m18_intervention.gif).

| M10b · BC + RL | M14 + D4-TTA | M14 · SPO + DRC | M18 · M14 + Action Risk |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m10b.gif" alt="M10b on L9" width="240"> | <img src="docs/figures/demos/m14_d4_tta.gif" alt="M14 D4-TTA on L9" width="240"> | <img src="docs/figures/demos/m14.gif" alt="M14 on L9" width="240"> | <img src="docs/figures/demos/m18.gif" alt="M18 on L9" width="240"> |

| M15 · SimBaV2 | M17 · DRC-GRU | M16 · PQN-BTR | M13 · ExIt-SIL DRC |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m15.gif" alt="M15 on L9" width="240"> | <img src="docs/figures/demos/m17.gif" alt="M17 on L9" width="240"> | <img src="docs/figures/demos/m16.gif" alt="M16 on L9" width="240"> | <img src="docs/figures/demos/m13_drc.gif" alt="M13 DRC on L9" width="240"> |

| M13 · ExIt-SIL SimBa | M10a · DRC + SIL | M12 · DRC | M12 · SimBa |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m13_simba.gif" alt="M13 SimBa on L9" width="240"> | <img src="docs/figures/demos/m10a.gif" alt="M10a on L9" width="240"> | <img src="docs/figures/demos/m12_drc.gif" alt="M12 DRC on L9" width="240"> | <img src="docs/figures/demos/m12_simba.gif" alt="M12 SimBa on L9" width="240"> |

| M11 · DRC | M11 · SimBa | M9 · DRC Planning | M8 · LSTM |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m11_drc.gif" alt="M11 DRC on L9" width="240"> | <img src="docs/figures/demos/m11_simba.gif" alt="M11 SimBa on L9" width="240"> | <img src="docs/figures/demos/m9.gif" alt="M9 on L9" width="240"> | <img src="docs/figures/demos/m8.gif" alt="M8 on L9" width="240"> |

| M6 · FS4 + D4 | M4 · Relational MHSA | M3 · Action Masking | M5 · SimBa |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m6.gif" alt="M6 on L9" width="240"> | <img src="docs/figures/demos/m4.gif" alt="M4 on L9" width="240"> | <img src="docs/figures/demos/m3.gif" alt="M3 on L9" width="240"> | <img src="docs/figures/demos/m5.gif" alt="M5 on L9" width="240"> |

| M1 · CoordSpatial | M7 · BeBold | M2 · PLR | PPO · Step 8 | A2C · Step 8 |
| --- | --- | --- | --- | --- |
| <img src="docs/figures/demos/m1.gif" alt="M1 on L9" width="190"> | <img src="docs/figures/demos/m7.gif" alt="M7 on L9" width="190"> | <img src="docs/figures/demos/m2.gif" alt="M2 on L9" width="190"> | <img src="docs/figures/demos/ppo_step8.gif" alt="PPO Step 8 on L9" width="190"> | <img src="docs/figures/demos/a2c_step8.gif" alt="A2C Step 8 on L9" width="190"> |

## Quick Start

```bash
cd multi_floor_maze
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run mfm/demo/map_viewer.py
```

[Dataset & Map Viewer](docs/DATASET.md) · [Codebase Architecture](docs/ARCHITECTURE.md) · [Reproduction Commands](docs/EXPERIMENT_REPORT.md#8-champion-checkpoints--reproduction-commands)

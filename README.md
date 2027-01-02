# Multi-Floor Maze RL

Huấn luyện agent vượt mê cung nhiều tầng từ quan sát cục bộ, đánh giá trên map test, BSP mới và hang động OOD.

[Báo cáo thực nghiệm](docs/EXPERIMENT_REPORT.md) · [Đối chứng M18](docs/M18_ACTION_RISK_EXPERIMENT.md) · [Phương pháp](docs/LITERATURE_AND_METHODS.md) · [Checkpoint](docs/CHECKPOINTS.md)

## Kiến trúc (hiệu suất tăng dần)

1. **Global CNN & CoordSpatial**

![Baseline CNN và CoordSpatial](docs/figures/architectures/arch01_baseline_vs_coordspatial.png)

2. **Relational Self-Attention & LSTM**

![Relational attention và LSTM](docs/figures/architectures/arch02_relational_mhsa_and_lstm.png)

3. **PQN-BTR & phân phối Q**

![PQN-BTR và phân phối Q](docs/figures/architectures/arch06_sota_pqn_btr_pipeline.png)

4. **DRC Planning & DRC-GRU**

![DRC planning và DRC-GRU](docs/figures/architectures/arch04_drc_planning_and_gru.png)

5. **SimBa & SimBaV2**

![SimBa và SimBaV2](docs/figures/architectures/arch03_simba_vs_simbav2.png)

6. **SPO + HL-Gauss + DRC + ExIt-SIL**

![Kiến trúc M14 với DRC, SPO và ExIt-SIL](docs/figures/architectures/arch05_sota_spo_hlgauss_exitsil.png)

7. **Behavioral Cloning + MaskablePPO & Curriculum**

![Behavioral Cloning, RL và curriculum](docs/figures/architectures/arch07_bc_rl_and_curricula.png)

[Bản SVG](docs/figures/architectures/)

## Kết quả

**So sánh tổng thể**

![So sánh tỷ lệ thắng và SPL](docs/figures/charts/fig1_overall_comparison.png)

**Phân rã đóng góp Pure RL**

![Các bước cải thiện Pure RL](docs/figures/charts/fig2_pure_rl_ablation.png)

**Đường cong huấn luyện**

![Đường cong huấn luyện](docs/figures/charts/fig3_learning_curves.png)

**Tỷ lệ thắng theo level — Test**

![Tỷ lệ thắng theo level trên tập test](docs/figures/charts/fig4a_heatmap_test.png)

**Tỷ lệ thắng theo level — Hang động OOD**

![Tỷ lệ thắng theo level trên map hang động](docs/figures/charts/fig4b_heatmap_ood_ca.png)

<details>
<summary>So sánh đa trục (Radar)</summary>

![So sánh đa chỉ số](docs/figures/charts/fig5_multiaxis_radar.png)

</details>

<details>
<summary>Tác dụng của D4-TTA</summary>

![Ảnh hưởng của D4-TTA](docs/figures/charts/fig6_d4tta_comparison.png)

</details>

<details>
<summary>Quy mô tập train (20 / 40 / 80)</summary>

![Ảnh hưởng của quy mô dữ liệu train](docs/figures/charts/fig7_data_scaling.png)

</details>

## Agent chơi Level 9

Map test `L09_S0009` ([log từng lượt](docs/figures/demos/rollouts.json)) · [Ví dụ M18 đổi hành động trên L09_S0035](docs/figures/demos/m18_intervention.gif).

| M10b · BC + RL | M14 + D4-TTA | M14 · SPO + DRC | M18 · M14 + rủi ro |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m10b.gif" alt="M10b chạy L9" width="240"> | <img src="docs/figures/demos/m14_d4_tta.gif" alt="M14 D4-TTA chạy L9" width="240"> | <img src="docs/figures/demos/m14.gif" alt="M14 chạy L9" width="240"> | <img src="docs/figures/demos/m18.gif" alt="M18 chạy L9" width="240"> |

| M15 · SimBaV2 | M17 · DRC-GRU | M16 · PQN-BTR | M13 · ExIt-SIL DRC |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m15.gif" alt="M15 chạy L9" width="240"> | <img src="docs/figures/demos/m17.gif" alt="M17 chạy L9" width="240"> | <img src="docs/figures/demos/m16.gif" alt="M16 chạy L9" width="240"> | <img src="docs/figures/demos/m13_drc.gif" alt="M13 DRC chạy L9" width="240"> |

| M13 · ExIt-SIL SimBa | M10a · DRC + SIL | M12 · DRC | M12 · SimBa |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m13_simba.gif" alt="M13 SimBa chạy L9" width="240"> | <img src="docs/figures/demos/m10a.gif" alt="M10a chạy L9" width="240"> | <img src="docs/figures/demos/m12_drc.gif" alt="M12 DRC chạy L9" width="240"> | <img src="docs/figures/demos/m12_simba.gif" alt="M12 SimBa chạy L9" width="240"> |

| M11 · DRC | M11 · SimBa | M9 · DRC Planning | M8 · LSTM |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m11_drc.gif" alt="M11 DRC chạy L9" width="240"> | <img src="docs/figures/demos/m11_simba.gif" alt="M11 SimBa chạy L9" width="240"> | <img src="docs/figures/demos/m9.gif" alt="M9 chạy L9" width="240"> | <img src="docs/figures/demos/m8.gif" alt="M8 chạy L9" width="240"> |

| M6 · FS4 + D4 | M4 · Relational MHSA | M3 · Action Masking | M5 · SimBa |
| --- | --- | --- | --- |
| <img src="docs/figures/demos/m6.gif" alt="M6 chạy L9" width="240"> | <img src="docs/figures/demos/m4.gif" alt="M4 chạy L9" width="240"> | <img src="docs/figures/demos/m3.gif" alt="M3 chạy L9" width="240"> | <img src="docs/figures/demos/m5.gif" alt="M5 chạy L9" width="240"> |

| M1 · CoordSpatial | M7 · BeBold | M2 · PLR | PPO · Step 8 | A2C · Step 8 |
| --- | --- | --- | --- | --- |
| <img src="docs/figures/demos/m1.gif" alt="M1 chạy L9" width="190"> | <img src="docs/figures/demos/m7.gif" alt="M7 chạy L9" width="190"> | <img src="docs/figures/demos/m2.gif" alt="M2 chạy L9" width="190"> | <img src="docs/figures/demos/ppo_step8.gif" alt="PPO chạy L9" width="190"> | <img src="docs/figures/demos/a2c_step8.gif" alt="A2C chạy L9" width="190"> |

## Chạy dự án

```bash
cd multi_floor_maze
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run mfm/demo/map_viewer.py
```

[Dataset và trình xem map](docs/DATASET.md) · [Sơ đồ mã nguồn](docs/ARCHITECTURE.md) · [Lệnh benchmark và sinh hình](docs/EXPERIMENT_REPORT.md#8-checkpoint-vô-địch--lệnh-tái-lập-đầy-đủ)

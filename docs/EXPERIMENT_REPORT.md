# Báo cáo Thực nghiệm Tổng hợp — Multi-Floor Maze RL (Giai đoạn 8–12 & Chuỗi nghiên cứu M1–M17 + D4-TTA)

Báo cáo này tổng hợp toàn bộ quá trình chẩn đoán, thiết kế kiến trúc, nghiên cứu **26 bài báo RL (2018–2025)**, huấn luyện đa seed trên cụm 4 GPU (Waves 1–8) và đánh giá thống nhất trên **74 lượt kiểm chuẩn mô hình (41 nhóm phương pháp)** cho bài toán **Multi-Floor Maze** (9 level tăng dần độ khó: 1–3 tầng, chìa khóa, cửa khóa, cầu thang, bẫy, quái tuần tra/truy đuổi và bắn đạn).

Mọi mô hình đều được đánh giá trên cùng **3 bộ kiểm chuẩn độc lập (630 map chưa từng gặp)**:
1. **`maze_v1:test`** — **90 map** (10 map/level × 9 level) tách chặt theo `layout_id`, có lời giải tối ưu BFS để tính **SPL** (*Success weighted by Path Length*) và tỷ lệ bước (`step_ratio`).
2. **Unseen BSP** — **270 map** (30 map/level × 9 level) sinh mới hoàn toàn bằng thuật toán BSP với seed tách biệt (`20000+`).
3. **OOD Cellular Automata Caves** — **270 map** (30 map/level × 9 level) sinh bằng thuật toán hang động hữu cơ (`cellular_automata.py`), kiểm tra khả năng tổng quát hóa khác hoàn toàn phân phối hình học (OOD topology).

> **Nguyên tắc trung thực khoa học:** Toàn bộ bảng, biểu đồ và sơ đồ kiến trúc tách bạch rạch ròi giữa hai chế độ:
> - **Pure RL từ con số 0 (`Seq/Mixed/ALP-GMM`, `M1`–`M9`, `M10a`, `M11`–`M17` & `D4-TTA`):** 100% không dùng lời giải mẫu hay dữ liệu chuyên gia bên ngoài.
> - **Imitation-Bootstrapped RL (`M10b`):** Khởi động bằng Behavioral Cloning **chỉ trên tập `train`** (có đối xứng $D_4$ 8×, tuyệt đối không rò rỉ `validation`/`test`), sau đó tinh chỉnh bằng `MaskablePPO`.

---

## 1. Tóm tắt thành quả theo Roadmap (Giai đoạn 1–12 & SOTA Wave 8)

| Giai đoạn | Hạng mục | Trạng thái | Kết quả nổi bật |
|---|---|---|---|
| 1–7 | Luật game, BSP, Validator/Solver, Dataset `maze_v1`, Viewer, `MazeEnv` | ✅ Hoàn tất | 900/900 map phát lại thắng; chia 720 train / 90 val / 90 test không trùng `layout_id` |
| 8 | Chẩn đoán single-map & sửa lỗi reward | ✅ Hoàn tất | Gỡ lỗi Dash reward-hacking (`approach` không cắt ngưỡng) + đối chứng 12 lượt chốt `timeout = -5.0`; giải `L07_S0022` đúng **17/17 bước tối ưu** |
| 9 | Baseline PPO, A2C & biến thể (đa seed) | ✅ Hoàn tất | `Seq PPO`: `18.1% ± 1.4%`, `Seq A2C`: `20.0% ± 4.2%` — chẩn đoán rõ nút thắt mù không gian của `AdaptiveAvgPool2d(1)` |
| 10 | Benchmark thống nhất & bộ biểu đồ chuẩn | ✅ Hoàn tất | `mfm.evaluation.benchmark` + **74 file JSON** theo `scenario_id` + **8 biểu đồ** chuẩn `figures4papers` + **7 sơ đồ kiến trúc** SVG/PNG |
| 11 | Curriculum nâng cao (`Mixed`, `ALP-GMM`, `Rehearsal`, `PLR`, `ZPD`) | ✅ Hoàn tất | `Mixed` (`25.6%`) > `ALP-GMM` (`15.9%`) trên CNN cũ; kết hợp kiến trúc mới + `ZPD` + `ExIt-SIL` đẩy Pure RL từ `18.1%` lên `85.0%` (Wave 7 + TTA) |
| 12 | Data Scaling (`20/40/80`) & OOD Cellular Automata | ✅ Hoàn tất | Với $D_4$ 8×, `80 map/level` hoàn toàn đủ; chênh lệch giữa `maze_v1:test`, `Unseen BSP` và `OOD Cave` gần như bằng `0%` |
| Wave 2–7 | Khảo sát 20 bài báo nền tảng (`M1`–`M13` & `D4-TTA`) | ✅ Hoàn tất | **Pure RL đạt `85.0% ± 1.7%` Test / `87.8%` BSP / `85.7%` OOD** (`M13-DRC + D4-TTA`); **BC+RL (`M10b`) đạt `98.5% ± 1.4%` Test** (đỉnh `100.0%`, `SPL 0.920`) |
| **Wave 8** | **6 bài báo SOTA 2024–2025 (`M14`–`M17`, 100% Pure RL từ số 0)** | ✅ Hoàn tất | **`M14` (`SPO + HL-Gauss + DRC + D4-8× ExIt-SIL + EMA`)** đạt **`93.3% ± 2.4%` Test** (1× eval) và **`94.1% ± 4.3%` Test / `96.5% ± 0.6%` BSP / `96.0% ± 1.4%` OOD** với `D4-TTA` — đỉnh **`m14_spo_drc_tta_s0 = 100.0% (90/90)` Test · `SPL = 0.982`** (vượt mốc `SPL 0.938` của `BC+RL`!) · **`97.4%` BSP · `97.8%` OOD**, hoàn toàn **0 dữ liệu mẫu**! Nhánh Value-Based **`M16` (`PQN+BTR`)** đạt đỉnh **`97.8%` Test** (`s0`) không cần target network hay replay buffer. |

---

## 2. Chẩn đoán Bước 8 & hai nguyên nhân gốc rễ đã xử lý

1. **Lỗi trục lợi reward khi Dash (`approach` reward hacking):** Hàm reward cũ dùng `np.clip(dist_old - dist_new, -1, 1)` khiến agent có thể Dash 2 ô ra xa mục tiêu (`-1.0` bước) rồi đi bộ 2 bước quay lại (`+2.0` bước) để kiếm dương reward vô hạn (`+5.40` dù hết giờ thua). Bỏ cắt ngưỡng để giữ đúng tính chất thế năng chính xác $\Phi(s')-\Phi(s)$ (Ng et al., ICML 1999) đã triệt tiêu hoàn toàn hành vi này.
2. **Hiệu chuẩn phạt hết giờ (`timeout`):** Đối chứng 12 lượt trên `L05_S0000` và `L07_S0022` cho thấy `timeout = -18.0` làm phình phương sai `VecNormalize` và làm tụt hiệu năng ở L5, trong khi `timeout = 0.0` khiến agent chậm giải L7. Mức **`timeout = -5.0`** vừa ngăn chiến thuật đứng trốn vừa giữ ổn định chuẩn hóa reward, giúp giải hoàn hảo `L07_S0022` ở **100% tỷ lệ thắng, đúng 17/17 bước tối ưu (`+25.86`)**.
3. **Nguyên nhân gốc rễ khiến toàn bộ 9 lượt Baseline Wave 1 dừng ở L1–L2:** Nhánh CNN gốc (`SmallDictExtractor`) dùng `AdaptiveAvgPool2d(1)` xóa sạch vị trí tương đối của tường quanh agent. Trên map test chưa từng gặp, `Seq PPO` đâm tường đứng yên **`79%` tổng số bước (`stationary_ratio = 0.79`)**, dẫn đến `61/90` ván thua vì hết giờ và **`0%` đổi tầng**.

---

## 3. Tổng hợp kết quả thực nghiệm (74 lượt đánh giá, 41 nhóm)

Chi tiết cơ sở lý thuyết từ **26 bài báo RL (2018–2025)** cho từng phương pháp `M1`–`M17` & `D4-TTA` nằm tại [LITERATURE_AND_METHODS.md](LITERATURE_AND_METHODS.md). Dữ liệu gốc hợp nhất nằm tại [summary.json](../multi_floor_maze/outputs/evals/final_unified_benchmark/summary.json).

![So sánh tổng thể các phương pháp trên 4 chỉ số](figures/charts/fig1_overall_comparison.png)

### Bảng 1 — Kết quả kiểm chuẩn thống nhất trên 3 bộ đánh giá (630 map/mô hình)

| Nhóm phương pháp | Chế độ | Seeds | `maze_v1:test` (90) | Test SPL | Raw Return | Unseen BSP (270) | OOD Cave (270) |
|---|---|---:|---:|---:|---:|---:|---:|
| `random` | Baseline | 1 | 5.6% | 0.009 | -22.92 | 5.6% | 14.1% |
| `exp5_ent02` (CNN cũ) | Pure RL | 1 | 13.3% | 0.089 | -20.48 | 11.9% | 26.7% |
| `alp_gmm_ppo` (CNN cũ, Bước 11) | Pure RL | 3 | 15.9% ± 6.2% | 0.110 ± 0.056 | -10.09 | 14.3% ± 3.5% | 23.2% ± 7.0% |
| `exp4_smallnet` (CNN cũ) | Pure RL | 1 | 16.7% | 0.120 | -20.76 | 16.7% | 31.1% |
| `seq_ppo` (CNN cũ, Bước 9) | Pure RL | 3 | 18.1% ± 1.4% | 0.144 ± 0.011 | -20.21 | 14.3% ± 0.8% | 27.5% ± 2.6% |
| `seq_a2c` (CNN cũ, Bước 9) | Pure RL | 3 | 20.0% ± 4.2% | 0.145 ± 0.022 | -18.30 | 15.3% ± 2.6% | 29.0% ± 1.4% |
| `exp3_gamma095` (CNN cũ) | Pure RL | 1 | 20.0% | 0.142 | -18.76 | 10.7% | 27.8% |
| `mixed_ppo` (CNN cũ, Bước 11) | Pure RL | 3 | 25.6% ± 1.6% | 0.182 ± 0.053 | -4.19 | 20.7% ± 4.1% | 30.6% ± 2.5% |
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
| **`M14: SPO + HL-Gauss + D4-TTA`** | **Pure RL Grand Champion** | 3 | **94.1% ± 4.3%** *(peak **100.0%**)* | **0.926 ± 0.041** *(peak **0.982**)* | **+25.07** | **96.5% ± 0.6%** *(peak **97.4%**)* | **96.0% ± 1.4%** *(peak **97.8%**)* |
| `M10b: BC-only (train demos, D4 8×)` | Imitation | 1 | 96.7% | 0.902 | +28.73 | 93.3% | 97.0% |
| **`M10b: BC (train) + RL (DRC Planning)`** | **Imitation + RL** | 3 | **98.5% ± 1.4%** *(peak **100.0%**)* | **0.920 ± 0.013** *(peak 0.938)* | **+31.12** | **98.8% ± 0.6%** *(peak **99.6%**)* | **98.5% ± 0.5%** *(peak **98.9%**)* |

---

## 4. Phân tích đóng góp thành phần (Pure RL Ablation) & Đường cong học

![Phân rã đóng góp từng thành phần Pure RL từ 18.1% lên 94.1%](figures/charts/fig2_pure_rl_ablation.png)

![Đường cong học validation hai khung (Waves 1–7 và Wave 8 SOTA)](figures/charts/fig3_learning_curves.png)

### 5 bước nhảy kiến trúc & thuật toán đưa Pure RL từ `18.1%` lên `94.1%` (đỉnh `100.0%` · `SPL 0.982`)

1. **Bước nhảy 1 (`18.1% → 58.9%` — Sửa mù không gian & Action Masking, `M1`–`M8`):**
   - Thay `AdaptiveAvgPool2d(1)` bằng `CoordSpatialExtractor` (`IMPALA + CoordConv + 3×3/center/max`) cắt tỷ lệ đứng yên từ `0.79 → 0.07` và mở khóa toàn bộ `L4–L6` (`M1`: `55.6%`).
   - Thêm `MaskablePPO` (`M3`: `58.9%` Test / `60.0%` BSP) triệt tiêu hành động bất hợp lệ cục bộ.
2. **Bước nhảy 2 (`58.9% → 64.4%` — Lập kế hoạch ngầm `DRC T=5`, `M9`):**
   - Khối tích chập lặp chia sẻ trọng số `T=5` nhịp (`DeepPlanningConvExtractor`) + đối xứng $D_4$ (8×) + tách riêng Actor/Critic vượt toàn bộ `M1`–`M8` (kể cả Relational MHSA, SimBa và LSTM).
3. **Bước nhảy 3 (`64.4% → 85.0%` — Curriculum `ZPD` + `ExIt-SIL` + `D4-TTA`, `M10a`–`M13`):**
   - `ZPD` chống sụp đổ khi mở frontier, còn **M13 (`ExIt-SIL`)** lưu đường thắng ngắn nhất mà agent tự khám phá trên từng `scenario_id` tập train (`693–706/720` map train tự giải!) kết hợp Cosine LR toàn cục, đạt `75.0%` Test / `80.0%` BSP; áp dụng thêm **`D4-TTA`** đẩy `M13-DRC` tăng vọt **`+10.0%`** lên **`85.0%` Test / `87.8%` BSP / `85.7%` OOD**.
4. **Bước nhảy 4 (`85.0% → 94.1%` trung bình, đỉnh `100.0%` 90/90 & `SPL = 0.982` — Wave 8 SOTA `M14`–`M17`):**
   - **Loại bỏ nút thắt Critic MSE & `VecNormalize`:** Thay hồi quy giá trị MSE bằng **51-bin Symlog HL-Gauss categorical critic** (Farebrother et al., ICML 2024; DreamerV3, Nature 2025) giúp biểu diễn mượt phân phối return hai đỉnh (`-18` chết vs `+25` thắng).
   - **Thay PPO Clipping bằng ICML 2025 SPO + 1% Masked Unimix + Polyak EMA ($\tau=0.92$) + trên-GPU $D_4$-8× `ExIt-SIL`:** Mỗi chiến thắng hiếm ở `L7–L9` được nhân 8× chính xác trên GPU trong bước tự chưng cất, giúp toàn bộ **7/7 seed** thuộc nhánh SPO (`M14` ×3, `M15` ×2, `M17` ×2) hội tụ cực kỳ ổn định (`88.9%–96.7%` Test không seed nào gãy!).
   - **Tác dụng thực chiến của `D4-TTA` (Hình 6):** Vì `M13` chỉ lưu đường thắng ở 1 hướng gốc, `D4-TTA` mang lại bước nhảy `+7.8% đến +10.0%`. Ngược lại, `M14`–`M17` đã tự chưng cất với $D_4$-8× trực tiếp trên GPU nên bản 1× đã gần như đẳng biến; tuy vậy `D4-TTA` vẫn đẩy **`M14`** cải thiện trên cả 3 tập đánh giá (`93.3% → 94.1%` Test, `95.4% → 96.5%` BSP, `95.6% → 96.0%` OOD) và đưa **`m14_spo_drc_tta_s0`** đạt tròn **`90/90 = 100.0%` Test**, **0 lượt chết, 0 hết giờ**, và **`SPL = 0.982`**!
   - **So sánh Policy-Gradient (`M14`/`M15`/`M17`) vs Value-Based Off-Policy (`M16: PQN+BTR`):** `M16` chứng minh học $Q(\lambda)$ trực tuyến không cần target network hay replay buffer có thể chạm trần **`97.8%` Test** (`s0`, `98.9%` validation, giải `720/720` map train) và **`94.4%` Test** (`s2+TTA`), nhưng có phương sai giữa các seed cao hơn (`±9.3%`) so với nhánh SPO (`M14: ±2.4%`, `M15: ±0.6%`, `M17: ±0.0%`).
   - **Phát hiện vượt chuẩn lời giải BFS (`step_ratio = 0.81×–0.90×`):** Bộ giải BFS của `maze_v1` chỉ tìm đường đi bộ 1 ô/bước, trong khi `M14`, `M15`, `M17` tự học cách **kết hợp Dash 2 ô/bước an toàn qua hành lang và né quái**, rút ngắn trung bình `15%–19%` số bước so với lời giải BFS chuẩn và giúp `M14 + D4-TTA` đạt **Test `SPL` trung bình `0.926` (đỉnh `0.982`) — cao hơn cả `M10b` Imitation + RL (`0.920`, đỉnh `0.938`)**!

![Hiệu quả của 8-fold D4-TTA trước và sau khi suy luận đối xứng](figures/charts/fig6_d4tta_comparison.png)

---

## 5. Phân tích theo từng Level (`L1–L9`), Radar đa trục & Telemetry Wave 8

| Test Split (`maze_v1:test`, 90 map) | OOD Cellular Automata Caves (270 map) |
|---|---|
| ![Heatmap theo level trên maze_v1:test](figures/charts/fig4a_heatmap_test.png) | ![Heatmap theo level trên OOD Cellular Automata](figures/charts/fig4b_heatmap_ood_ca.png) |

![So sánh đa trục các cột mốc thuật toán (Radar 6 trục)](figures/charts/fig5_multiaxis_radar.png)

### Bảng 2 — Telemetry chi tiết từng seed đại diện trên `maze_v1:test` (90 map)

| Run đại diện | Thắng / Chết / Hết giờ | Test Win | SPL | Step Ratio | Stationary | Nhặt chìa / Mở cửa / Đổi tầng | L7 / L8 / L9 (Test) | BSP / OOD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `seq_ppo_s0` | 16 / 13 / 61 | 17.8% | 0.136 | 1.87× | 0.79 | 11% / 1% / 0% | 0% / 0% / 0% | 14.3% / 27.5% |
| `m3_maskable_coord_rehearsal_s0` | 53 / 26 / 11 | 58.9% | 0.531 | 1.11× | 0.04 | 34% / 26% / 33% | 10% / 0% / 0% | 60.0% / 65.6% |
| `m13_pure_exitsil_drc_s0` | 70 / 16 / 4 | 77.8% | 0.689 | 1.15× | 0.09 | 40% / 36% / 47% | 70% / 30% / 20% | 80.4% / 74.8% |
| `m13_drc_tta_s1` | 78 / 12 / 0 | 86.7% | 0.775 | 1.09× | 0.08 | 43% / 41% / 52% | 80% / 60% / 40% | 87.8% / 85.2% |
| `m16_pqn_btr_s0` (TD peak) | 88 / 0 / 2 | **97.8%** | 0.920 | 1.08× | 0.02 | 44% / 44% / 53% | 100% / 90% / 100% | 97.4% / 94.4% |
| `m16_pqn_btr_s1 / s2 / s3` | 69·81·68 thắng | 76.7·90.0·75.6% | 0.55–0.66 | 1.44–1.54× | 0.03 | 40–43% / 33–40% / 43–50% | 50–80% / 30–100% / 10–30% | 80–92% / 74–93% |
| `m17_drc_gru_s0 / s1` | 80/10/0 · 80/9/1 | 88.9% / 88.9% | 0.868 / 0.875 | 0.84× / 0.82× | 0.00–0.01 | 44% / 41–42% / 51–52% | 90–100% / 60–70% / 40% | 95.6·91.9% / 93.0·94.4% |
| `m15_simbav2_s0 / s1` | 83/6/1 · 82/8/0 | 92.2% / 91.1% | 0.904 / 0.901 | 0.83× / 0.80× | 0.00–0.01 | 43–44% / 43% / 51–53% | 100% / 80–90% / 40% | 93.3·95.2% / 94.1·92.2% |
| `m14_spo_drc_s0 / s1 / s2` (1×) | 87/2/1 · 83/6/1 · 82/8/0 | 96.7·92.2·91.1% | 0.924·0.914·0.890 | 0.81–0.90× | 0.01 | 44% / 41–44% / 52–56% | 90–100% / 80–90% / 50–90% | 96.7·95.6·94.1% / 97.4·94.8·94.4% |
| **`m14_spo_drc_tta_s0`** (Pure RL) | **90 / 0 / 0** | **100.0%** | **0.982** | **0.83×** | **0.01** | **44% / 44% / 56%** | **100% / 100% / 100%** | **97.4% / 97.8%** |
| `m14_spo_drc_tta_s1 / s2` | 83/7/0 · 81/9/0 | 92.2% / 90.0% | 0.908 / 0.886 | 0.81× / 0.82× | 0.00–0.01 | 44% / 41–43% / 53–56% | 90% / 60–90% / 50–60% | 96.3·95.9% / 94.4·95.9% |
| **`m10b_bc_rl_s0 / s1 / s2`** (BC+RL) | **87/0/3 · 89/0/1 · 90/0/0** | **96.7·98.9·100.0%** | 0.915·0.908·0.938 | 1.07–1.16× | 0.02–0.03 | 44% / 44% / 54–56% | 100% / 93% / 100% | 98.8% / 98.5% |

- Trên **OOD Cellular Automata Caves (270 map, Hình 4b)**, **`M14 + D4-TTA`** đạt **`99%–100%`** xuyên suốt `L1–L6`, **`92%`** ở `L7`, **`93%`** ở `L8` và **`80%`** ở `L9` (`96.0%` trung bình toàn bộ 9 level, chỉ kém `M10b` Imitation+RL đúng `2.5%` dù 100% tự học từ con số 0!).

---

## 6. Sơ đồ Kiến trúc Mạng & Quy trình Thuật toán (Vector SVG + 3× Retina PNG)

Các sơ đồ có bản [SVG vector và PNG 300 DPI](figures/architectures/). Bảng màu và bố cục vẽ theo phong cách `figures4papers` kết hợp sơ đồ vòng lặp agent–môi trường kiểu `CV-RL`. Toàn bộ khung nhìn mê cung, bản đồ đặc trưng CNN/CoordSpatial, bốn head attention, chuẩn đặc trưng SimBa/SimBaV2 và quỹ đạo siêu cầu, năm nhịp quy hoạch DRC, trạng thái ẩn LSTM/GRU, phân phối giá trị HL-Gauss/Q và đường đi BFS trên tập train đều được trích trực tiếp từ lượt chạy thật của các checkpoint `best` trên map `L09_S0009` (lưu tại `mfm.evaluation.arch_samples`); chỉ sáu biểu đồ cột curriculum ở Hình 7b là sơ đồ minh họa trọng số lấy mẫu.

1. **Global CNN và CoordSpatial + action masking**
   ![Baseline vs CoordSpatial](figures/architectures/arch01_baseline_vs_coordspatial.png)
2. **Relational self-attention và LSTM của RecurrentPPO**
   ![Relational MHSA and LSTM](figures/architectures/arch02_relational_mhsa_and_lstm.png)
3. **Residual SimBa và nội suy chuẩn hóa trên siêu cầu SimBaV2**
   ![SimBa vs SimBaV2](figures/architectures/arch03_simba_vs_simbav2.png)
4. **Năm nhịp quy hoạch trong một quyết định và trạng thái GRU qua các quyết định**
   ![DRC Planning and DRC-GRU](figures/architectures/arch04_drc_planning_and_gru.png)
5. **SPO, critic HL-Gauss, ExIt-SIL và tổ hợp đối xứng khi suy luận**
   ![M14 SPO HL-Gauss ExIt-SIL](figures/architectures/arch05_sota_spo_hlgauss_exitsil.png)
6. **PQN, mục tiêu Munchausen, đầu phân phối Q và ExIt-Q**
   ![M16 PQN BTR Pipeline](figures/architectures/arch06_sota_pqn_btr_pipeline.png)
7. **Behavior cloning trên tập train, MaskablePPO và sáu chiến lược curriculum**
   ![BC-RL and Curricula](figures/architectures/arch07_bc_rl_and_curricula.png)

Tham khảo cách trình bày vòng cập nhật, hình học chuẩn hóa và sơ đồ trải theo thời gian trong [DeepSeekMath, Hình 4](https://arxiv.org/html/2402.03300#S4.F4), [SimBaV2, phần Architecture](https://davian-robotics.github.io/SimbaV2/index.html) và [Interpreting Emergent Planning, Hình 1](https://tuphs28.github.io/projects/interpplanning/).

---

## 7. Bước 12 — Đánh giá độ đủ dữ liệu (`20` vs `40` vs `80`) & Tổng quát hóa OOD

![Đường cong Data Scaling: 20 vs 40 vs 80 map train mỗi level](figures/charts/fig7_data_scaling.png)

| Số map train / level (`maze_v1`) | Pure RL (`M10a DRC`) Test | Pure RL OOD Cave | `BC + RL` (`M10b DRC`) Test | `BC + RL` Unseen BSP | `BC + RL` OOD Cave |
|---:|---:|---:|---:|---:|---:|
| **20** (180 map tổng) | 71.1% | 74.8% | 93.3% | 95.6% | 98.5% |
| **40** (360 map tổng) | 67.8% | 71.1% | 97.8% | 95.9% | 96.7% |
| **80** (720 map tổng) | **73.7%** *(M14: 94.1%)* | **73.6%** *(M14: 96.0%)* | **98.5%** | **98.8%** | **98.5%** |

**Kết luận cho câu hỏi "lượng dữ liệu `maze_v1` có đủ không?":**
- **Có — 80 map train/level của `maze_v1` hoàn toàn đủ để huấn luyện mô hình tổng quát hóa cực tốt.** Nhờ đối xứng nhị diện $D_4$ (8×), 720 map train tương đương 5.760 địa hình đẳng cấu; ngay cả **100% Pure RL (`M14 + D4-TTA`)** trên đúng 720 map train này đã đạt **`96.5%` Unseen BSP** và **`96.0%` OOD Cave** (vượt xa điểm bão hòa ở `40 → 80` map).
- **Tổng quát hóa OOD không suy giảm:** Khi chuyển từ phòng chữ nhật BSP sang hang động hữu cơ **Cellular Automata**, cả **`M14 + D4-TTA`** (`94.1%` Test → **`96.0%` OOD Cave**) lẫn **`M10b`** (`98.5%` Test → `98.5%` OOD Cave) đều giữ nguyên hoặc tăng nhẹ tỷ lệ thắng, chứng minh mạng đã học thuật toán điều hướng–mở khóa–lập kế hoạch cục bộ tổng quát thay vì ghi nhớ địa hình.

---

## 8. Checkpoint vô địch & Lệnh tái lập đầy đủ

Kho cục bộ có **74 JSON đánh giá** và **30 checkpoint** theo seed và biến thể của `M1–M17`. Bộ dự báo rủi ro M18 được lưu riêng.
- **Master benchmark JSON (74 mô hình / 41 nhóm):** [`summary.json`](../multi_floor_maze/outputs/evals/final_unified_benchmark/summary.json)
- [Danh mục checkpoint theo phương pháp và seed](CHECKPOINTS.md)

Bước dựng sơ đồ chạy trực tiếp bằng `matplotlib` và đọc tensor đã ghi sẵn trong `outputs/figure_samples/arch_samples.npz` (thêm `--refresh` để chạy lại các checkpoint `best` trên map `L09_S0009`).

```bash
cd multi_floor_maze

# 1. Tạo alias theo phương pháp và đánh giá M14 với 8-fold D4-TTA
python -m mfm.models.organize_checkpoints
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mfm.evaluation.benchmark \
  --dataset maze_v1 --split test --procedural-maps 30 --ood-ca-maps 30 --d4-tta \
  --models m14

# 2. Hợp nhất toàn bộ benchmark JSON và tái sinh toàn bộ 8 biểu đồ + 7 sơ đồ kiến trúc
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mfm.evaluation.merge_benchmarks
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mfm.evaluation.generate_paper_charts
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mfm.evaluation.generate_arch_diagrams

# 3. Chạy toàn bộ bộ kiểm thử đơn vị (unit tests)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -q
```

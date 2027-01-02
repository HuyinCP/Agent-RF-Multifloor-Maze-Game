# Tổng hợp 26 bài báo RL (2018–2025) & 17 phương pháp thử nghiệm trên Multi-Floor Maze

Tài liệu này đúc kết các phát hiện chính từ **26 bài báo học tăng cường (2018–2025)** (gồm 20 bài nền tảng từ Waves 2–7 và 6 bài SOTA 2024–2025 trong Wave 8) trong nhóm bài toán mê cung sinh tự động, lập kế hoạch ngầm và học tăng cường sâu ổn định (MiniGrid, MiniHack/NetHack, Procgen, Sokoban, Atari, POMDP), ánh xạ trực tiếp vào các nút thắt đã đo được trên `maze_v1`, và định nghĩa **17 phương pháp thực nghiệm (`M1`–`M17`) kèm `D4-TTA`** chạy đối chứng trên cùng tập đánh giá: **90 map `maze_v1:test`**, **270 map BSP sinh mới**, và **270 map OOD Cellular Automata**.

---

## Phần 1 — 20 bài báo tham khảo theo 5 trục kỹ thuật

### Trục 1: Kiến trúc không gian, quan hệ & lập kế hoạch ngầm
1. **Espeholt et al. (ICML 2018)** — *IMPALA*: Residual CNN stem (`_ResBlock`) giúp ổn định gradient ở mạng thị giác RL.
2. **Liu et al. (NeurIPS 2018)** — *CoordConv*: Nối 2 kênh tọa độ chuẩn hóa `(dx, dy) ∈ [-1, 1]` để CNN phá vỡ tính bất biến tịnh tiến và biết chính xác hướng tương đối quanh agent.
3. **Zambaldi et al. (ICLR 2019)** — *Relational Deep Reinforcement Learning* (Box-World): Kết hợp CNN + Multi-Head Self-Attention trên các ô không gian để suy luận quan hệ tầm xa giữa chìa khóa, cửa khóa, cầu thang và quái.
4. **Parisotto et al. (ICML 2020)** — *GTrXL (Stabilizing Transformers for RL)*: Dùng Pre-LayerNorm (`norm_first=True`) và kết nối cổng (gated residual) để Transformer/Attention hội tụ ổn định dưới policy gradient.
5. **Guez et al. (ICML 2019)** & **Bush et al. (ICLR 2025 Oral)** — *Deep Repeated Conv / Interpreting Emergent Planning in Model-Free RL*: Lặp lại một lõi tích chập chia sẻ trọng số nhiều nhịp (`T=5`) có cổng và nối tắt đầu vào để lan truyền đường đi qua toàn bộ cửa sổ `9×9`, tạo năng lực lập kế hoạch ngầm và tổng quát hóa địa hình tốt hơn.
6. **Lee et al. (ICLR 2025)** — *SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL*: Khối Residual-LayerNorm MLP (`x + Linear(ReLU(Linear(LN(x))))`) giúp mở rộng sức chứa mạng PPO mà không bị sụp đổ hoặc overfit.
7. **Cobbe et al. (ICML 2021)** — *PPG (Phasic Policy Gradient)* & **Garcin et al. (ICLR 2024)** — *Studying the Interplay Between Actor and Critic Representations*: Tách riêng mạng đặc trưng của Actor và Critic (`share_features_extractor=False`) để sai số giá trị lớn từ các level khó (`death = -18`) không phá hủy đặc trưng điều hướng của Actor.

### Trục 2: Ràng buộc không gian hành động & đối xứng dữ liệu
8. **Huang & Ontañón (FLAIRS 2022)** — *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms*: Chứng minh về mặt lý thuyết rằng loại bỏ hành động bất hợp lệ trước softmax (`MaskablePPO`) giữ gradient không chệch và vượt xa cách phạt reward âm (đặc biệt khi `action 9` cầu thang chỉ hợp lệ trên đúng 1 ô/tầng).
9. **Laskin et al. (NeurIPS 2020)** — *RAD*, **Raileanu et al. (NeurIPS 2021)** — *DrAC*, & **Van der Pol et al. (NeurIPS 2020)** — *MDP Homomorphic Networks*: Khai thác đối xứng nhóm nhị diện **$D_4$ (4 phép xoay × 2 phép lật = 8×)** trên lưới 2D cùng hoán vị hướng hành động chính xác để nhân 720 map train thành **5.760 địa hình đẳng cấu** mà không gây rò rỉ dữ liệu.

### Trục 3: Trí nhớ cho POMDP (quan sát cục bộ `9×9` nhiều tầng)
10. **Parisotto & Salakhutdinov (ICLR 2018)** — *Neural Map*: Chỉ ra mạng feedforward mất phương hướng trong mê cung lớn và cần trạng thái nhớ theo lịch sử di chuyển.
11. **Ni et al. (ICML 2022)** — *Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs*: Khi thiết kế đúng cấu trúc và tách nhánh LSTM cho Actor/Critic (`RecurrentPPO`), RNN model-free đạt hiệu năng rất mạnh trên bài toán POMDP.
12. **Samvelyan et al. (NeurIPS 2021)** — *MiniHack* & **Hambro et al. (NeurIPS 2022)** — *NetHack Challenge*: Khẳng định tầm quan trọng của đặc trưng biểu tượng/trạng thái + trí nhớ (FrameStack / LSTM) khi xử lý hầm ngục nhiều phòng có quái di động.

### Trục 4: Khám phá có hướng (Hard Exploration trong mê cung chìa–cửa)
13. **Ng, Harada & Russell (ICML 1999)** — *Potential-Based Reward Shaping*: Chứng minh hàm thế năng chính xác $\Phi(s')-\Phi(s)$ bảo toàn policy tối ưu (cơ sở toán học của việc gỡ lỗi reward-hacking khi Dash ở Bước 8).
14. **Raileanu & Rocktäschel (ICLR 2020)** — *RIDE*: Khám phá nội sinh theo từng episode cho MiniGrid sinh tự động.
15. **Zhang et al. (ICLR 2021)** — *BeBold: Exploration Beyond the Boundary of Explored Regions*: Thưởng biên khám phá có kiểm soát $\max(1/\sqrt{N(s')} - 1/\sqrt{N(s)}, 0)$ giúp vượt ranh giới phòng cũ mà không tạo dao động vô hạn; khi gắn thêm trạng thái túi đồ `(x, y, floor, keys_collected, doors_opened)`, agent có động lực quay lại hành lang cũ sau khi nhặt chìa để mở cửa khóa.
16. **Henaff et al. (NeurIPS 2022)** — *E3B (Exploration via Elliptical Episodic Bonuses)*: Khẳng định tầm quan trọng của đếm mới theo từng episode trên MiniGrid/MiniHack.

### Trục 5: Curriculum tự động, chống quên & khởi tạo bằng trình diễn (train-only)
17. **Portelas et al. (CoRL 2019)** — *ALP-GMM*: Tự động chọn nhiệm vụ theo tốc độ tiến bộ tuyệt đối (Absolute Learning Progress).
18. **Jiang et al. (ICML 2021)** — *Prioritized Level Replay (PLR)*: Ưu tiên phát lại các map có sai số hàm giá trị (`L1 value error`) cao kết hợp độ lâu chưa gặp (`staleness`), vừa tự sinh curriculum vừa tăng tổng quát hóa.
19. **Rolnick et al. (NeurIPS 2019)** — *CLEAR* & **Klink et al. (NeurIPS 2020)** — *Self-Paced Deep RL*: Ôn tập chống quên (`Rehearsal`) ưu tiên các level cũ có tỷ lệ thắng validation sụt giảm kết hợp mở rộng biên độ khó mượt mà.
20. **Hessel et al. (AAAI 2019)** — *PopArt* / **Hafner et al. (Nature 2025)** — *Mastering Diverse Control Tasks through World Models (DreamerV3)*, **Oh et al. (ICML 2018)** — *Self-Imitation Learning*, **Ecoffet et al. (Nature 2021)** — *Go-Explore*, & **Piterbarg, Pinto & Fergus (NeurIPS 2023)** — *NetHack is Hard to Hack*: Ổn định đa thang reward (`symlog`, 1% `Unimix`), tự bắt chước đường thắng và nhánh khởi động Behavioral Cloning (chỉ trên tập `train`) rồi tinh chỉnh RL để giải bài toán chân trời dài nhiều tầng có quái.

### Trục 6: Đột phá SOTA 2024–2025 cho Pure RL từ con số 0 (Wave 8: `M14`–`M17` & `D4-TTA`)
21. **Xie et al. (ICML 2025)** — *Simple Policy Optimization (SPO)*: Thay hàm cắt cứng PPO (gây triệt tiêu gradient tại biên cắt $\epsilon$) bằng hàm phạt khoảng cách Total-Variation bậc hai mượt $-\frac{|A|}{2\epsilon}(r - 1)^2$, giữ tín hiệu cập nhật liên tục và ổn định hơn ở chế độ lợi thế lớn.
22. **Farebrother et al. (ICML 2024)** — *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL (HL-Gauss)*: Huấn luyện Critic như bài toán phân loại 51 lớp làm mịn chuẩn tắc (Histogram Loss-Gauss) trong không gian `symlog`, loại bỏ hoàn toàn nhiễu gradient của MSE và hiện tượng trôi `VecNormalize` khi phân phối return phân cực mạnh (`-18` chết vs `+25` thắng).
23. **Lee et al. (ICML 2025 Spotlight)** — *Hyperspherical Normalization for Scalable Deep Reinforcement Learning (SimBaV2)*: Chuẩn hóa $L_2$ toàn bộ đặc trưng lên siêu cầu đơn vị, thay phép cộng residual bằng nội suy cầu học được ($\tilde{h} = \text{norm}(h + \alpha (y - h))$) kèm chiếu chuẩn trọng số sau mỗi bước cập nhật (`project_weights_`) để ngăn sụp đổ hạng đặc trưng và neuron chết.
24. **Gallici et al. (ICLR 2025)** — *Simplifying Deep Temporal Difference Learning (PQN)*: Huấn luyện song song nhiều môi trường bằng $Q(\lambda)$ trực tuyến **không cần target network và không cần replay buffer**, dùng LayerNorm triệt tiêu phân kỳ *Deadly Triad* cho nhánh Value-Based Off-Policy/TD.
25. **Clark et al. (ICML 2025)** — *Beyond The Rainbow (BTR)* & **Vieillard et al. (NeurIPS 2020)** — *Munchausen RL*: Kết hợp `SpectralNorm`, thưởng mềm nội tại Munchausen ($\tau \log \pi_{\text{soft}}$) và phân phối 51-bin HL-Gauss $Q(s,a)$ — khi kết hợp với tự neo biên lớn $D_4$-8× (`ExIt-Q`) tạo ra nhánh Value-Based không cần policy gradient nhưng vẫn đạt trần cực cao.
26. **Anthony et al. (NeurIPS 2017)** — *Thinking Fast and Slow with Deep Learning and Tree Search (ExIt)* & **Gulcehre et al. (2023)** — *Reinforced Self-Training (ReST)* kết hợp đối xứng $D_4$ trên GPU & **D4-TTA**: Mỗi đường thắng ngắn nhất mà agent tự khám phá ở tập train được nhân 8× chính xác trên GPU theo toàn bộ nhóm nhị diện $D_4$ trong bước tự chưng cất, đồng thời áp dụng tổng hợp xác suất đẳng biến 8 phép biến đổi (`D4-TTA`) lúc suy luận.

---

## Phần 2 — 17 phương pháp đúc kết cho chuỗi thực nghiệm (`M1`–`M17`) & `D4-TTA`

Mọi phương pháp đều giữ nguyên luật game và tập đánh giá `maze_v1:test` (90 map), Unseen BSP (270 map) và OOD Cellular Automata (270 map). Các phương pháp **Pure RL (`M1`–`M9`, `M10a`)** hoàn toàn không dùng lời giải mẫu; nhánh **Imitation-Bootstrapped RL (`M10b`)** tách riêng rõ ràng và chỉ dùng lời giải thuộc tập `train`.

| Mã | Tên phương pháp | Dựa trên bài báo | Đóng góp chính cần kiểm chứng |
|---|---|---|---|
| **M1** | `CoordSpatial + Rehearsal PPO` | IMPALA + CoordConv + CLEAR | Sửa mù không gian (`AdaptiveAvgPool2d(1)`) và chống quên level cũ (không dùng action mask) |
| **M2** | `MaskablePPO + CoordSpatial + PLR` | Huang & Ontañón (2022) + Jiang et al. (2021) | Loại hành động bất hợp lệ cục bộ + ưu tiên map theo L1 value error |
| **M3** | `MaskablePPO + CoordSpatial + Rehearsal` | Tổng hợp M1 + M2 | Kết hợp biên ôn tập ổn định của M1 với Masking của M2 |
| **M4** | `Relational MHSA + MaskablePPO + Rehearsal` | Zambaldi et al. (2019) + GTrXL (2020) | Self-Attention trên toàn bộ `9×9` ô + CLS trạng thái để bắt quan hệ chìa–cửa–quái tầm xa |
| **M5** | `SimBa + Decoupled Actor-Critic + MaskablePPO` | Lee et al. (ICLR 2025) + Garcin et al. (ICLR 2024) | Tách riêng encoder Actor/Critic + khối SimBa LayerNorm chống nhiễu gradient từ L7–L9 |
| **M6** | `FrameStack(4) + D4 Symmetry (8×) + MaskablePPO` | RAD/MDP Homomorphic (2020) + MiniHack | Xếp chồng 4 khung hình nhìn vận tốc quái/đạn + nhân 8× đối xứng hình học $D_4$ |
| **M7** | `BeBold Inventory Exploration + MaskablePPO` | Zhang et al. (ICLR 2021) + E3B (2022) | Thưởng biên khám phá gắn trạng thái `(keys, doors)` để đẩy agent mở khóa cửa nhiều tầng |
| **M8** | `RecurrentPPO (LSTM) + CoordSpatial + Rehearsal` | Ni et al. (ICML 2022) + Neural Map | Trí nhớ hồi quy LSTM cho bài toán POMDP 2–3 tầng có hành lang cụt |
| **M9** | `Deep Repeated Conv Planning (T=5) + D4 + Decoupled MaskablePPO` | Bush et al. (ICLR 2025 Oral) + Guez (2019) + Garcin (2024) | Lõi tích chập lập kế hoạch lặp `T=5` nhịp chia sẻ trọng số + $D_4$ + tách Actor-Critic |
| **M10a** | `ZPD + SIL + BeBold + DRC/SimBa + FS4 + D4 + Decoupled MaskablePPO` | Tổng hợp `M1`–`M9` + Oh et al. (ICML 2018 SIL) + ZPD | Nhánh **Pure RL** kết hợp toàn bộ phát hiện tốt nhất từ `M1`–`M9` kèm ZPD chống sốc biên độ khó và tự bắt chước đường thắng |
| **M10b** | `BC (train-only, D4 8×) + MaskablePPO (DRC Planning + FS4)` | Ecoffet (Nature 2021) + Piterbarg et al. (NeurIPS 2023) | Nhánh **Imitation-Bootstrapped RL** tách riêng hoàn toàn (chỉ dùng lời giải tập `train`, tuyệt đối không rò rỉ `val`/`test`) |
| **M11** | `M10a + Stratified Per-Level SIL + Enemy-Aware Shoot Mask` | Oh et al. (ICML 2018) + Huang & Ontañón (FLAIRS 2022) | Chia bộ nhớ SIL theo từng tầng `L1..L9` để chiến thắng hiếm ở `L7–L9` không bị đẩy ra; chặn bắn súng vô nghĩa khi không có quái trong tầm |
| **M12** | `M11 + ZPD-FullReach` | ProCuRL / ZPD + Stratified SIL | Mở khóa dò đồng thời `L7–L9` sớm hơn sau khi làm chủ `L1–L5` để đưa thêm chuyển trạng thái `L9` vào bộ nhớ SIL |
| **M13** | `ExIt-SIL (Per-Scenario Best-Win Self-Distillation) + True Cosine LR` | Anthony et al. (NeurIPS 2017 ExIt) + Gulcehre et al. (2023 ReST) + Andrychowicz et al. (ICLR 2021) | **100% Pure RL**: lưu duy nhất đường thắng ngắn nhất mà agent tự tìm ra trên từng `scenario_id` tập train, tự chưng cất NLL + sửa lỗi suy giảm LR theo chunk thành Cosine LR toàn cục liên tục |
| **M14** | `SPO + 51-bin Symlog HL-Gauss + Unimix 1% + DRC (T=5) + D4-8× ExIt-SIL + EMA` | Xie et al. (ICML 2025) + Farebrother et al. (ICML 2024) + DreamerV3 (Nature 2025) + Bush et al. (ICLR 2025) | **100% Pure RL SOTA (Wave 8 Champion)**: bỏ `VecNormalize` và PPO clipping, thay bằng SPO + Critic phân loại 51-bin HL-Gauss + tự chưng cất $D_4$-8× trên GPU + AdamW + Polyak EMA ($\tau=0.92$) |
| **M15** | `SimBaV2 (Hyperspherical LERP + Weight Proj.) + SPO + HL-Gauss + D4-8× ExIt-SIL` | Lee et al. (ICML 2025 Spotlight) + Xie et al. (ICML 2025) + Farebrother et al. (ICML 2024) | **100% Pure RL**: thay kiến trúc lặp DRC bằng bộ trích xuất siêu cầu SimBaV2 (không lặp thời gian nhưng chuẩn hóa $L_2$ toàn mạng + chiếu trọng số sau bước AdamW) |
| **M16** | `PQN + BTR Munchausen + SpectralDRC + 10×51 HL-Gauss Q(λ) + D4-8× ExIt-Q` | Gallici et al. (ICLR 2025) + Clark et al. (ICML 2025) + Farebrother et al. (ICML 2024) | **100% Pure RL Value-Based (không policy gradient, không target net, không replay buffer)**: học $Q(\lambda)$ song song 16 môi trường với thưởng mềm Munchausen + biên lớn tự neo `ExIt-Q` |
| **M17** | `Recurrent DRC-GRU (BPTT L=32) + SPO + HL-Gauss + Trajectory-Consistent D4 ExIt-SIL` | Bush et al. (ICLR 2025) + Ni et al. (ICML 2022) + Xie et al. (ICML 2025) | **100% Pure RL hồi quy**: gắn lõi `GRU` (ẩn 128, reset trạng thái theo `1-d_t`) lên đỉnh DRC (`T=5`) với BPTT phân đoạn `L=32` và tự chưng cất nhất quán theo toàn bộ chuỗi $D_4$ |
| **D4-TTA** | `Exact 8-Fold Dihedral Equivariant Test-Time Augmentation` | Van der Pol et al. (NeurIPS 2020) | Bỏ phiếu trung bình xác suất trên cả 8 phép xoay/lật $D_4$ (kèm 8 trạng thái ẩn song song cho mạng hồi quy `M17`) tại thời điểm suy luận — không huấn luyện thêm |

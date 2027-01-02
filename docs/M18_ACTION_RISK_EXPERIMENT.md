# M18 · Xếp hạng hành động theo rủi ro mất HP

## Khoảng trống

Trên 1.890 lượt đánh giá M14 1× đã lưu (3 checkpoint × 630 map), agent thua
91 lượt. Trong số đó có 83 lượt chết, đều ở L7–L9. Riêng L9 có 52 lượt chết
và 2 lượt hết giờ trên 210 lượt. Khi dùng D4-TTA, 69 trong 76 lượt thua vẫn
là chết. Tín hiệu này cho thấy khả năng sống sót là một mục tiêu cải tiến
đo được. Kết quả cũ chỉ phân biệt chết và hết giờ, nên chưa quy số lượt chết
cho từng loại hiểm họa.

Hai subagent phản biện hai cách tạo nhãn. Một cách dự báo mất máu trong
bốn bước từ quỹ đạo đã chạy, nên chịu ảnh hưởng của những hành động tiếp
theo và ít nhãn cho các lựa chọn hiếm. Cách được chọn thử tất cả hành động
hợp lệ từ cùng một trạng thái và giảm chân trời xuống một bước. Thiết kế
này đo trực tiếp chênh lệch mất HP giữa các lựa chọn trước mắt. Rủi ro
tích lũy qua nhiều bước nằm ngoài mục tiêu của head.

M14 có mask hành động hợp lệ và critic phân phối cho giá trị trạng thái. M18
bổ sung một ước lượng riêng về mất HP ở bước kế tiếp cho từng hành động. Ý
tưởng liên quan đến các phương pháp tách mục tiêu nhiệm vụ khỏi mô hình ước
lượng rủi ro. Đóng góp ở đây là cách thu nhãn và áp dụng bộ xếp hạng cục bộ
cho agent mê cung hiện có.
[Recovery RL](https://arxiv.org/abs/2010.15920) · [Safe Reinforcement Learning via Shielding](https://arxiv.org/abs/1708.08611)

## Phương pháp đã chốt qua phản biện

- **Thu dữ liệu.** Chạy ba checkpoint M14 trên 240 map train L7–L9, mỗi
  checkpoint chạy trên toàn bộ 240 map. Dùng xác suất 10% để lấy một hành động
  ngẫu nhiên hợp lệ. Tại những trạng thái có hiểm họa nhìn thấy, thử từng hành
  động hợp lệ từ cùng một trạng thái trên các bản sao độc lập của simulator.
  Nhãn của một hành động bằng 1 nếu HP giảm sau một bước.
- **Huấn luyện.** Một CNN nhỏ dùng quan sát bốn khung `64 × 9 × 9` và vector
  60 chiều để dự đoán 10 xác suất. Tính binary cross-entropy trên các hành
  động hợp lệ. D4 xoay hoặc phản chiếu quan sát và hoán vị tương ứng
  cả mask lẫn nhãn hành động. Một số quy tắc phá hòa của đối thủ phụ thuộc
  hướng tuyệt đối trong simulator.
- **Suy luận.** Giữ checkpoint M14 cố định. Khi quan sát mới nhất chứa
  hiểm họa và HP còn tối đa 50%, xét các hành động hợp lệ có xác suất chính
  sách ít nhất bằng 25% của hành động ưu tiên. Ưu tiên điểm
  `log π(a | o) − λ P(mất HP bước kế tiếp | o, a)`.
  Nhãn phụ lấy từ simulator trên train. Suy luận dùng quan sát và mask của
  policy, không gọi nhánh mô phỏng hay lời giải mẫu.

## Thiết kế đánh giá

Chọn ứng viên trong `λ ∈ {0.5, 1, 2, 4}` trên validation gộp ba seed. Xếp
theo số thắng L7–L9, số chết ít hơn, SPL cao hơn, rồi λ nhỏ hơn. Cổng áp
dụng yêu cầu thêm ít nhất một lượt thắng L7–L9 và giữ được mọi lượt thắng
cũ ở L1–L6 so với λ = 0. Chốt λ và trạng thái cổng trước khi chạy bộ đánh
giá. Một ứng viên trượt cổng vẫn được đo theo cặp ở mức thăm dò.

Mỗi cặp dùng cùng checkpoint M14, cùng map và suy luận 1×. Báo cáo tập test
cố định, BSP và Cave với seed gốc, cùng BSP và Cave với seed mới. Chỉ tiêu
chính là lượt thắng L7–L9. Các chỉ tiêu phụ gồm L9, chết, hết giờ, lượt
chuyển từ thua sang thắng hoặc ngược lại, SPL trên tập test, và số lần đổi
hành động. Khoảng bootstrap trong JSON lấy mẫu theo map trong từng level
và giữ chung kết quả của ba checkpoint trên cùng map.

## Kết quả

Head học từ 28.588 bước rollout, trong đó có 25.489 trạng thái nhìn thấy
hiểm họa. Các bản sao tạo 178.401 lượt thử hành động, gồm 47.500 nhãn mất
HP. BCE trên dữ liệu train giảm từ 0,5034 xuống 0,0794 sau 10 epoch.

| λ trên validation | Thắng L7–L9 / 90 | Chết L7–L9 | SPL L7–L9 | Mất lượt thắng ở L1–L6 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 76 | 12 | 0,8198 | 0 |
| 0,5 | 75 | 12 | 0,8110 | 0 |
| 1 | 76 | 11 | 0,8221 | 0 |
| **2** | **77** | **10** | **0,8270** | **0** |
| 4 | 76 | 11 | 0,8182 | 0 |

Ứng viên λ = 2 qua cổng validation. Bảng dưới gộp ba checkpoint trong mỗi
bộ đánh giá, với số liệu theo thứ tự M14 1× → M18.

| Bộ đánh giá | Thắng L7–L9 | Chết L7–L9 | Thắng L9 | Thua → thắng | Thắng → thua |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test cố định | 73 → 73 / 90 | 16 → 16 | 20 → 20 / 30 | 1 | 1 |
| BSP gốc | 234 → 237 / 270 | 34 → 30 | 66 → 68 / 90 | 4 | 1 |
| Cave gốc | 235 → 238 / 270 | 33 → 30 | 70 → 70 / 90 | 8 | 5 |
| BSP mới | 222 → 226 / 270 | 41 → 37 | 60 → 63 / 90 | 6 | 2 |
| Cave mới | 226 → 228 / 270 | 44 → 41 | 67 → 64 / 90 | 6 | 4 |
| **Tổng** | **990 → 1.002 / 1.170** | **168 → 154** | **283 → 285 / 390** | **25** | **13** |

M18 cho thêm 12 lượt thắng ở L7–L9 (+1,03 điểm phần trăm), giảm 14 lượt
chết và thêm 2 lượt hết giờ. Hai bộ procedural mới tăng từ 448 lên 454
lượt thắng trong 540 lượt ở L7–L9. Tỷ lệ thắng ở Cave mới tăng ở nhóm
L7–L9 nói chung, trong khi riêng L9 giảm 3 lượt. SPL trên test cố định
giảm nhẹ từ 0,9091 xuống 0,9080, với cùng 252/270 lượt thắng.

M18 đổi 440 hành động trong 12.029 bước thỏa điều kiện máu và hiểm họa.
Khoảng bootstrap 95% của thay đổi tỷ lệ thắng L7–L9 ở từng bộ đều chứa
hoặc chạm 0. Kết quả ủng hộ một mức cải thiện nhỏ trên map thủ tục,
với độ bất định đáng kể ở từng bộ và một điểm yếu còn lại trên Cave L9.
Đối chứng λ = 0 khớp kết quả từng lượt của 1.890 benchmark M14 1× đã lưu.
Toàn bộ 73 kiểm thử đều đạt.

## Tái lập

Chạy từ thư mục `multi_floor_maze/`.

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

Các tệp `train_summary.json`, `selection.json`, `original_paired.json` và
`fresh_paired.json` nằm cùng thư mục với checkpoint của head. Các thư mục
con lưu kết quả cho từng map, seed và mức λ.

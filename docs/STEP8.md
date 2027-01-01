# Bước 8 — Kiểm tra agent trên map cố định

Mỗi lượt huấn luyện khởi tạo policy mới và lặp lại đúng một kịch bản thuộc tập train của `maze_v1`. Hai encoder nhận cùng observation, reward và số bước tương tác. Chúng dùng chung kích thước đầu ra 128 và cấu hình actor–critic.

| Encoder | Đầu ra CNN trước khi ghép với vector | Tham số policy |
|---|---:|---:|
| `global` | 64 đặc trưng sau khi gộp về `1×1` | 95.083 |
| `spatial` | 576 đặc trưng sau khi gộp về `3×3` | 160.619 |

Hai encoder chênh nhau 65.536 tham số ở lớp ghép đặc trưng. Khi so sánh kết quả, cần tính đến cả cách giữ vị trí và chênh lệch kích thước mạng.

## Cấu hình đối chứng

| Kịch bản | Lời giải đã lưu | Ngân sách mỗi lượt | Thuật toán và seed |
|---|---:|---:|---|
| `L01_S0000` | 5 bước | 30.720 | PPO và A2C, seed 0 |
| `L05_S0000` | 17 bước | 153.600 | PPO và A2C, seed 0 và 1 |
| `L07_S0002` | 35 bước | 153.600 | PPO và A2C, seed 0 |
| `L09_S0000` | 106 bước | 153.600 | PPO seed 0, A2C seed 0 và 1 |

Mỗi lượt chạy trên CPU với 4 môi trường cố định. Cứ 5.120 bước huấn luyện, policy chọn hành động một cách xác định trong 3 lần đánh giá trên cùng kịch bản. `solved_at` ghi mốc đầu tiên đạt 3 đợt đánh giá thắng liên tiếp. Các lần lặp đo khả năng tái hiện trên kịch bản đã học. Mỗi lượt vẫn dùng hết ngân sách để so được cả checkpoint cuối.

Ví dụ chạy cặp đối chứng PPO cho Level 7 từ thư mục `multi_floor_maze/`.

```bash
for encoder in global spatial; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        .venv/bin/python -m mfm.training.single_map \
        --dataset maze_v1 --scenario L07_S0002 --algo ppo --seed 0 \
        --extractor "$encoder" --timesteps 153600 --full-budget \
        --eval-every 5120 --eval-episodes 3 --output-dir outputs/single_map/step8
done
```

Thư mục kết quả chứa checkpoint và JSON của từng lượt. JSON ghi tỷ lệ thắng, chết và hết giờ, return, số bước, số ô đã thăm, chìa đã nhặt, cửa đã mở, số lần đổi tầng và tỷ lệ bước giữ nguyên vị trí.

## Kết quả

Đã chạy đủ 22 lượt đối chứng. Bảng đếm số lượt có checkpoint cuối thắng ở cả 3 lần đánh giá xác định.

| Kịch bản | `global` | `spatial` |
|---|---:|---:|
| `L01_S0000` | 2/2 | 2/2 |
| `L05_S0000` | 3/4 | 0/4 |
| `L07_S0002` | 0/2 | 0/2 |
| `L09_S0000` | 0/3 | 0/3 |

Ở Level 5, PPO `global` đạt 1/2 seed và A2C `global` đạt 2/2 seed. Ba checkpoint thắng đi hết 15, 15 và 17 bước. Trong các checkpoint cuối ở Level 7 và 9, agent chỉ thăm được 7–14 ô, mở 0 cửa và đổi tầng 0 lần. Lấy mẫu hành động từ các checkpoint đó cũng cho 0/80 ván thắng ở Level 7 và 0/120 ở Level 9.

Hai phép thử bổ sung giúp khoanh vùng lỗi.

- **Học từ lời giải đã lưu.** Huấn luyện có giám sát trên 35 cặp observation–action ở Level 7 và 106 cặp ở Level 9. Cả hai encoder phát lại thắng trên chính kịch bản đã học. Điều này xác nhận cả hai policy có thể biểu diễn một đường thắng khi đã thấy các hành động cần thực hiện.
- **Tạm bỏ quái ở Level 7.** Chạy lại hai lượt A2C seed 0 với cùng địa hình, vật phẩm, reward và ngân sách. Encoder `global` có thời điểm thắng 30% trong 100 episode train gần nhất, nhưng checkpoint cuối vẫn 0/3 khi chọn hành động xác định. Encoder `spatial` ở checkpoint cuối thăm 27 ô so với 8 ô trong bản có quái, và vẫn 0/3 trận thắng. Các bản sao này chỉ được dùng trong bộ nhớ, từ cùng kịch bản `L07_S0002`.

Giữ `global` làm baseline cho vòng kiểm tra tiếp theo. Tiêu chí qua Bước 8 ở các map có khóa, cửa và quái vẫn chưa đạt. Kết quả hiện tại ưu tiên kiểm tra riêng tín hiệu mục tiêu, reward khi đổi mục tiêu và khả năng khám phá. Việc chuyển sang encoder lớn hơn hoặc chạy nhiều bước hơn cần có đối chứng cho từng thay đổi.

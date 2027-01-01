# Hướng dẫn đọc mã nguồn Multi-Floor Maze

Thư mục [multi_floor_maze](../multi_floor_maze/) là nơi chạy các lệnh Python. Mã ứng dụng nằm trong package [mfm](../multi_floor_maze/mfm/). Các đường dẫn trong bảng dưới đây tính từ package này.

## Bắt đầu từ một lượt chơi

1. Mở [config/curriculum.py](../multi_floor_maze/mfm/config/curriculum.py) để xem cấu hình cấp 1 rồi so sánh với cấp 9. Mỗi cấp mô tả kích thước, số tầng, tài nguyên, quái, khóa và giới hạn bước.
2. Đọc [MazeEnv.reset](../multi_floor_maze/mfm/env/maze_env.py). Hàm lấy bản đồ từ dataset (`MazeEnv(dataset="maze_v1")`), từ `options["scenario"]`/`options["map_data"]`, hoặc gọi [ProceduralMapGenerator](../multi_floor_maze/mfm/generation/generator.py), sau đó tạo trạng thái agent, enemy và các hệ thống vật lý. Xem [DATASET.md](DATASET.md) cho toàn bộ pipeline sinh map → dataset → môi trường.
3. Theo dõi `MazeEnv.step` trong cùng file. Một bước xử lý hành động, cập nhật khám phá và khoảng cách, xử lý đạn và enemy, rồi kiểm tra kết thúc. Các hệ số nằm trong [config/rewards.py](../multi_floor_maze/mfm/config/rewards.py).
4. Xem [env/observation.py](../multi_floor_maze/mfm/env/observation.py) để hiểu cách tạo tensor hình ảnh và vector trạng thái. [env/navigation.py](../multi_floor_maze/mfm/env/navigation.py) chọn mục tiêu trung gian và tính khoảng cách BFS.

Giao diện công khai vẫn hỗ trợ `from mfm.env import MazeEnv, CURRICULUM, Tile, ProceduralMapGenerator`. Các module bên trong có thể import trực tiếp từ module định nghĩa lớp.

## Tìm nơi chỉnh sửa

| Thành phần | Module | Vai trò |
|---|---|---|
| Địa hình | `generation/bsp.py` | Chia phòng, nối hành lang, phân vùng |
| Chìa khóa và cửa | `generation/locks.py` | Tìm ô trống, điểm chặn và vị trí chìa |
| Kiểm tra bản đồ | `validation/maps.py` | Kiểm tra tĩnh đầy đủ và chỉ số độ khó (`generation/validation.py` giữ hàm cũ cho notebook) |
| Solver | `solvers/` | BFS theo chìa/cửa/tầng và phát lại lời giải trong `MazeEnv` |
| Dataset | `dataset/` | Schema, build, lưu/đọc có checksum, chia split, lấy mẫu, thống kê |
| Thực thể | `entities/` | Trạng thái agent, ba loại enemy và đạn |
| Tương tác | `mechanics/` | Xử lý va chạm đạn và tiếng động |
| Policy | `models/extractors.py`, `models/builders.py` | Kết hợp CNN và MLP, khởi tạo PPO hoặc A2C |
| Checkpoint | `models/checkpoints.py` | Tìm file theo tên thí nghiệm hoặc đường dẫn và tải model |
| Giao diện | `demo/` | CLI và Streamlit dùng chung cấu hình bản đồ tùy chỉnh; `demo/map_viewer.py` xem dataset |
| Hiển thị | `rendering/` | Vẽ frame, xuất GIF, bản đồ và công thức README |

Bộ sinh dùng cùng một nguồn số ngẫu nhiên cho bố cục và vị trí vật thể. Vị trí enemy được chọn bởi `generation/enemies.py` từ cùng seed, nên một seed cố định toàn bộ trạng thái ban đầu và có thể lưu vào dataset.

## Huấn luyện và đánh giá

Từ `multi_floor_maze/`, các lệnh `python -m mfm.training.ppo`, `python -m mfm.training.a2c` và `python -m mfm.training.experiments` đều đi vào [training/trainer.py](../multi_floor_maze/mfm/training/trainer.py). Xem [README](../README.md) để cài đặt và tra các lệnh đầy đủ.

- `config/training.py` quy định lịch học, ngân sách bước và ngưỡng thắng. `config/experiments.py` định nghĩa năm cấu hình thí nghiệm.
- `training/env_factory.py` tạo các môi trường song song và chuẩn hóa reward. `training/callbacks.py` tổng hợp log.
- `evaluation/evaluator.py` dùng dải seed bắt đầu từ 9000 để kiểm tra tiến độ. A2C chạy riêng được học thêm 200.000 bước nếu chưa đạt ngưỡng. PPO chạy riêng và các thí nghiệm học thêm tối đa 200.000 bước, giới hạn theo ngân sách cấp hiện tại.
- `evaluation/experiments.py` mặc định đánh giá 100 bản đồ mỗi cấp từ seed 20000, lưu JSON gồm reward, tỷ lệ thắng, số bước và nguyên nhân kết thúc.

## Dữ liệu và notebook

[paths.py](../multi_floor_maze/mfm/paths.py) xác định vị trí file theo thư mục mã nguồn. Model, kết quả đánh giá, GIF và ảnh bản đồ sinh ra nằm trong `multi_floor_maze/outputs/`, được Git bỏ qua. Thư mục `assets/` ở gốc repository chứa hình minh họa dùng cho README.

Hai [notebook Jupyter](../notebooks/) nghiên cứu cách sinh bản đồ và curriculum ALP-GMM. Có thể mở từ gốc repository, `notebooks/` hoặc `multi_floor_maze/`. Trên Kaggle, sao chép cả package `mfm/` vào `/kaggle/working/`. Notebook Zeppelin giữ phần triển khai riêng. Xem [hướng dẫn Zeppelin](ZEPPELIN_STRUCTURE.md) để đối chiếu kết quả thí nghiệm.

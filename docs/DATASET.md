# Quy trình sinh map, dataset và tích hợp vào MazeEnv

Tài liệu này mô tả pipeline 7 bước: luật game → sinh map → validator/solver → lưu dataset → xem map → dataset `maze_v1` → `MazeEnv`. Mọi lệnh chạy từ thư mục `multi_floor_maze/`.

```text
config/curriculum.py ──► generation/ (BSP, khóa, vật phẩm, enemy)
                              │
                              ▼
          validation/maps.py  validate() + analyze()   (kiểm tra tĩnh)
          solvers/state_space.py  BFS (vị trí, chìa, cửa)
          solvers/replay.py  phát lại trong MazeEnv     (kiểm tra động)
                              │
                              ▼
          dataset/builder.py ─► datasets/maze_v1/  (JSON + checksum)
                              │
             ┌────────────────┼──────────────────┐
             ▼                ▼                  ▼
   demo/map_viewer.py   MazeEnv(dataset=…)   evaluation/evaluator.py
```

## 1. Luật game và schema

- [env/rules.py](../multi_floor_maze/mfm/env/rules.py): `RULES_VERSION` và hàm `outcome()` dùng chung cho môi trường và replay. Đổi luật ảnh hưởng tới lời giải đã lưu thì phải tăng `RULES_VERSION`; dataset cũ sẽ bị từ chối khi đọc.
- [dataset/schema.py](../multi_floor_maze/mfm/dataset/schema.py): `Scenario` là ảnh chụp trạng thái đầu ván, gồm địa hình, vật thể, vị trí và đường tuần tra của enemy, cấu hình level, chỉ số độ khó và một **lời giải chứng minh** (`solution`). Tọa độ luôn là `(x, y, floor)`, mảng được truy cập `[floor][y, x]`.
- `layout_id` là SHA-256 của địa hình (tường, sàn, cầu thang), bỏ qua vị trí vật thể. Hai scenario cùng địa hình luôn nằm trong cùng một split.

## 2–3. Sinh map, validator và solver

| Bước | Module | Kết quả |
|---|---|---|
| Sinh | `generation/generator.py` | Map BSP nhiều tầng theo seed |
| Enemy | `generation/enemies.py` | Vị trí và đường tuần tra theo seed, có thể lưu |
| Kiểm tra tĩnh | `validation/maps.py` `validate()` | Số lượng vật thể, cầu thang ghép cặp, liên thông, mọi cửa đều bắt buộc, không vượt `max_steps` |
| Chỉ số | `validation/maps.py` `analyze()` | Độ dài đường ngắn nhất, ngõ cụt, nhánh, số cửa bắt buộc, số lần đổi tầng, mật độ bẫy… |
| Solver | `solvers/state_space.py` | BFS trên trạng thái (vị trí, chìa đã nhặt, cửa đã mở) |
| Kiểm tra động | `solvers/replay.py` | Phát lại trong `MazeEnv` với bẫy và enemy; thử đường né bẫy trước, rồi đường ngắn nhất, có bắn enemy đứng cạnh |

Một scenario chỉ được nhận khi **phát lại lời giải trong `MazeEnv` kết thúc bằng chiến thắng**. Vì vậy agent không bao giờ bị đưa vào map không thể thắng.

## 4. Lưu và đọc dataset

```text
datasets/maze_v1/
├── manifest.json            # phiên bản schema/luật, số lượng, checksum SHA-256 mọi file
├── generation_config.json   # seed, generator, cấu hình từng level
├── build_report.json        # số seed đã thử và lý do loại bỏ
├── statistics.json          # thống kê chỉ số theo level và split
├── layouts/level_XX.json    # địa hình, mỗi layout một dòng
├── scenarios/level_XX.json  # vật thể, enemy, chỉ số, lời giải, mỗi scenario một dòng
└── splits/{train,validation,test}.json
```

- [dataset/storage.py](../multi_floor_maze/mfm/dataset/storage.py) `Dataset`: đọc, kiểm tra checksum, `ids(split, level)`, `load(scenario_id)`.
- [dataset/splitter.py](../multi_floor_maze/mfm/dataset/splitter.py): chia theo layout, phân tầng theo độ dài đường đi, khoảng 80/10/10 mỗi level.
- [dataset/sampling.py](../multi_floor_maze/mfm/dataset/sampling.py) `ScenarioSource`: train xáo trộn theo seed, validation/test duyệt theo thứ tự cố định.

## 5. Xem và kiểm tra map

```shell
python -m streamlit run mfm/demo/map_viewer.py
```

Chọn dataset, split, level và scenario; xem các tầng cạnh nhau, đường đi của solver, phát lại từng bước lời giải và chạy lại kiểm tra.

## 6. Dataset `maze_v1`

```shell
python -m mfm.dataset.builder --version maze_v1 --levels 1-9 --per-level 100   # ~1 phút
python -m mfm.dataset.validate --dataset maze_v1                              # kiểm tra lại toàn bộ
python -m mfm.dataset.statistics --dataset maze_v1
```

- 900 scenario, 100 địa hình khác nhau mỗi level; 720 train, 90 validation, 90 test (10 mỗi level).
- Build có tính tất định: cùng `--seed` cho ra các file giống hệt nhau (kiểm tra bằng checksum).
- Dung lượng khoảng 1,2 MB, được commit cùng mã nguồn. Dùng `--force` để ghi đè một phiên bản; nên tạo tên mới (`maze_v2`) khi thay đổi generator hoặc luật.

## 7. Dùng dataset trong MazeEnv, train và đánh giá

```python
from mfm.env import MazeEnv

env = MazeEnv(dataset="maze_v1", split="train", level=5)          # lấy mẫu split train
env = MazeEnv(dataset="maze_v1", scenario_id="L09_S0003")         # cố định một map
env.reset(options={"scenario_id": "L05_S0010"})                     # chọn map trong split
```

- Ở chế độ dataset, cấu hình game lấy từ scenario; chỉ được ghi đè `rewards`. Không thể truyền `map_data` ngoài để vượt qua split.
- `info` của mỗi bước có `scenario_id`, `split` và `outcome` để truy lại map khi agent thất bại.
- Train trên dataset (chưa chạy trong đợt này): `python -m mfm.training.ppo --dataset maze_v1`. Mỗi level train trên split train và kiểm tra tiến độ trên split validation.
- Đánh giá: `evaluation.evaluator.evaluate_scenarios(model, "maze_v1", split="test", level=9)` chạy mỗi scenario test đúng một lần.
- Không truyền `--dataset` thì mọi thứ giữ nguyên cách cũ: sinh map mới ở mỗi lần reset.

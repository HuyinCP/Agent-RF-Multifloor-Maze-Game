# Phương pháp và checkpoint

Chạy từ thư mục `multi_floor_maze/` sau khi đồng bộ thư mục `outputs/champions/`.

```sh
python -m mfm.models.organize_checkpoints
```

Lệnh tạo liên kết tương đối tại `outputs/checkpoints/<method>/`. Mỗi `seed-N`
trỏ đến thư mục run có cả trọng số và `summary.json`. Liên kết `best` chọn
theo tỷ lệ thắng validation cao nhất, sau đó đến SPL validation nếu có, rồi
seed nhỏ hơn. Các thư mục run gốc tiếp tục dùng được. `outputs/` là kho dữ
liệu cục bộ, nằm ngoài Git.

| Nhóm | Phương pháp | Seed cục bộ | Seed best | Validation best |
| --- | --- | --- | --- | --- |
| `m1` | CoordSpatial + Rehearsal | 0 | 0 | 53,3% |
| `m2` | MaskablePPO + CoordSpatial + PLR | 0 | 0 | 51,1% |
| `m3` | MaskablePPO + CoordSpatial + Rehearsal | 0 | 0 | 60,0% |
| `m4` | Relational Attention + Action Masking | 0 | 0 | 56,7% |
| `m5` | SimBa + MaskablePPO | 0 | 0 | 62,2% |
| `m6` | Frame Stack + D4 + CoordSpatial | 0 | 0 | 61,1% |
| `m7` | BeBold + CoordSpatial | 0 | 0 | 54,4% |
| `m8` | RecurrentPPO · LSTM | 0 | 0 | 53,3% |
| `m9` | DRC Planning + D4 | 0 | 0 | 60,0% |
| `m10a` | ZPD + SIL · DRC | 0 | 0 | 78,9% |
| `m10b` | Behavioral Cloning + RL · DRC | 0, 1, 2 | 1 | 98,9% |
| `m11-drc` | Stratified SIL + Enemy Mask · DRC | 0 | 0 | 72,2% |
| `m11-simba` | Stratified SIL + Enemy Mask · SimBa | 0, 1 | 0 | 71,1% |
| `m12-drc` | ZPD-FullReach + Stratified SIL · DRC | 0 | 0 | 76,7% |
| `m12-simba` | ZPD-FullReach + Stratified SIL · SimBa | 0 | 0 | 71,1% |
| `m13-drc` | ExIt-SIL · DRC | 0, 1 | 1 | 80,0% |
| `m13-simba` | ExIt-SIL · SimBa | 0 | 0 | 78,9% |
| `m14` | SPO + HL-Gauss · DRC | 0, 1, 2 | 0 | 96,7% |
| `m15` | SPO + HL-Gauss · SimBaV2 | 0, 1 | 0 | 92,2% |
| `m16` | PQN + BTR · Spectral DRC | 0, 2 | 0 | 98,9% |
| `m17` | SPO + HL-Gauss · DRC-GRU | 0, 1 | 1 | 92,2% |
| `m18` | Bộ dự báo mất HP cho M14 | Dùng lại M14 | `base` trỏ M14 seed 0 | [Đối chứng M18](M18_ACTION_RISK_EXPERIMENT.md) |

Benchmark nhận tên phương pháp hoặc đường dẫn run để lấy đúng frame stack,
mask và kiến trúc từ metadata. Có thể truyền trực tiếp thư mục trong
`outputs/champions/` trên hệ thống không hỗ trợ symlink.

```sh
python -m mfm.evaluation.benchmark --models m14 m16 --procedural-maps 0
python -m mfm.evaluation.benchmark --models outputs/checkpoints/m14/seed-1 --procedural-maps 0
python -m mfm.evaluation.benchmark --models outputs/checkpoints/m18/base --procedural-maps 0 \
  --labels m18 --risk-head outputs/checkpoints/m18/head.pt --risk-strength 2
```

Tái tạo GIF M14 trên L9. Ảnh được lưu thành `outputs/demos/m14.gif`.

```sh
python -m mfm.rendering.gifs --model m14 --scenario L09_S0009 --label m14 \
  --seed 0 --frame-skip 2 --duration 150
```

`outputs/champions/` có 30 checkpoint chính sách cho M1–M17. M18 dùng checkpoint
M14 và bộ dự báo rủi ro lưu riêng. `outputs/run_summaries/` lưu lịch sử train,
`outputs/evals/` lưu benchmark, còn `outputs/single_map/` lưu các checkpoint
huấn luyện trên từng map. [Log các GIF Level 9](figures/demos/rollouts.json)

## Mã huấn luyện

| Phương pháp | Mã nguồn |
| --- | --- |
| M1–M9, M10a, M11–M13 | [Research lab](../multi_floor_maze/mfm/training/research_lab.py) |
| M10b | [BC + RL](../multi_floor_maze/mfm/training/bc_rl.py) |
| M14, M15, M17 | [SPO](../multi_floor_maze/mfm/training/sota_rl.py) |
| M16 | [PQN-BTR](../multi_floor_maze/mfm/training/pqn_btr.py) |
| M18 | [Action risk](../multi_floor_maze/mfm/training/action_risk.py) |

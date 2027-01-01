"""
Chơi trên map tự custom: người dùng set kích thước, bẫy, quái, khóa;
chọn bộ não (model) để agent chơi, có thể xuất GIF.

Usage:
  # Map 11x11, 2 tầng, 2 bẫy, 1 patrol floor 0, dùng exp2_a2c, xuất GIF
  python -m mfm.demo.play --width 11 --height 11 --n-floors 2 --traps 2 --enemies "patrol:0" --model exp2_a2c --output demos/custom.gif

  # Map khó: 13x13, 3 tầng, 3 bẫy, 2 khóa, sniper+chaser+patrol, dùng exp3 PPO
  python -m mfm.demo.play --width 13 --height 13 --n-floors 3 --traps 3 --locks 2 \\
    --enemies "sniper:0,chaser:1,patrol:2" --model exp3_ppo_gamma095 --seed 99

  # Chỉ chạy, in kết quả, không tạo GIF
  python -m mfm.demo.play --width 9 --height 9 --model exp2_a2c --no-gif
"""

import argparse
from pathlib import Path

from mfm.demo.custom_map import build_custom_config
from mfm.models.checkpoints import load_model, resolve_model
from mfm.paths import DEMOS_DIR, ROOT
from mfm.rendering.gifs import GIF_DURATION, run_episode, save_gif


def main():
    ap = argparse.ArgumentParser(
        description="Chơi map custom với agent (chọn model), có thể xuất GIF."
    )
    # Map
    ap.add_argument("--width", type=int, default=11, help="Chiều rộng map (số ô)")
    ap.add_argument("--height", type=int, default=11, help="Chiều cao map (số ô)")
    ap.add_argument("--n-floors", type=int, default=1, help="Số tầng")
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Số bước tối đa (mặc định theo kích thước)",
    )
    ap.add_argument("--name", type=str, default="Custom", help="Tên map (hiển thị)")
    # Vật cản / đồ
    ap.add_argument("--traps", type=int, default=0, help="Số bẫy")
    ap.add_argument("--health", type=int, default=3, help="Số health pack")
    ap.add_argument("--ammo", type=int, default=2, help="Số ammo pack")
    ap.add_argument("--locks", type=int, default=0, help="Số cặp cửa/chìa")
    ap.add_argument(
        "--enemies",
        type=str,
        default=None,
        help='Quái: "patrol:0,chaser:1,sniper:0" (type:tầng, cách nhau bằng dấu phẩy)',
    )
    # Agent
    ap.add_argument("--agent-hp", type=int, default=10, help="HP agent")
    ap.add_argument("--agent-ammo", type=int, default=5, help="Ammo xuất phát")
    ap.add_argument("--agent-stamina", type=int, default=5, help="Stamina")
    ap.add_argument(
        "--start-floor",
        type=int,
        default=None,
        help="Tầng bắt đầu (mặc định: tầng cao nhất)",
    )
    ap.add_argument("--goal-floor", type=int, default=0, help="Tầng đích")
    # Model & chạy
    ap.add_argument(
        "--model",
        type=str,
        required=True,
        help="Bộ não: exp2_a2c, exp3_ppo_gamma095, hoặc đường dẫn .zip",
    )
    ap.add_argument("--seed", type=int, default=42, help="Seed sinh map")
    ap.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn lưu GIF (không đặt = không ghi file)",
    )
    ap.add_argument(
        "--no-gif", action="store_true", help="Chỉ chạy, in kết quả, không tạo GIF"
    )
    ap.add_argument(
        "--duration", type=int, default=GIF_DURATION, help="Ms mỗi frame GIF"
    )
    args = ap.parse_args()

    if args.start_floor is None:
        args.start_floor = max(0, args.n_floors - 1)

    config = build_custom_config(args)
    print("Config map:", {k: v for k, v in config.items()})

    model_path, model_type = resolve_model(args.model)
    print(f"Load model: {model_path} ({model_type})")
    model = load_model(model_type, model_path)
    label = model_path.stem.replace("_final", "")

    frames, info, total_r = run_episode(model, config, label, seed=args.seed)
    win = info.get("win", False)
    steps = info.get("steps", len(frames) - 1)
    print(
        f"  Kết quả: {'WIN' if win else 'LOSE'} | steps={steps} | reward={total_r:+.2f} | frames={len(frames)}"
    )

    if not args.no_gif:
        out_path = args.output
        if not out_path:
            tag = "WIN" if win else "LOSE"
            DEMOS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = DEMOS_DIR / f"custom_{label}_seed{args.seed}_{tag}.gif"
        out_path = Path(out_path)
        if not out_path.is_absolute():
            out_path = (ROOT / out_path).resolve()
        save_gif(frames, out_path, duration=args.duration)
        print(f"  GIF: {out_path}")


if __name__ == "__main__":
    main()

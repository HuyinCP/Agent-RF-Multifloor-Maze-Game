"""
Generate GIF demos of trained agents (PPO / DQN / A2C) playing each level.
Style: Zeppelin-UI inspired — grid map + side HUD panel with live stats.

Usage:
  # Chế độ mặc định: quét outputs/ tìm ppo_level_*.zip, dqn_level_*.zip và
  # các thư mục exp* (exp1_ppo, exp2_a2c, ...), với mỗi checkpoint chạy 3 seed → lưu GIF vào outputs/demos/
  python -m mfm.rendering.gifs

  # Chỉ một exp + level (vd: exp2_a2c, level 5), 1 seed
  python -m mfm.rendering.gifs --exp exp2_a2c --level 5

  # Chỉ một exp, tất cả level 1–9, 3 seed (giống mặc định nhưng chỉ exp đó)
  python -m mfm.rendering.gifs --exp exp2_a2c

  # Chỉ định file model trực tiếp
  python -m mfm.rendering.gifs --model outputs/exp2_a2c/exp2_a2c_final.zip --level 3 --seed 42

  # Ghi đè kích thước map lúc test (vd: map 15x15, 2 tầng)
  python -m mfm.rendering.gifs --exp exp2_a2c --level 9 --width 15 --height 15 --n-floors 2
"""

import argparse
import copy
import logging
from pathlib import Path

from mfm.config.curriculum import CURRICULUM
from mfm.env import MazeEnv
from mfm.models.checkpoints import load_model, model_type_for, resolve_model
from mfm.paths import DEMOS_DIR, OUTPUTS
from mfm.rendering.renderer import render_frame

logger = logging.getLogger(__name__)

GIF_DURATION = (
    350  # ms mỗi frame (tăng → GIF chạy chậm hơn; 200 nhanh, 400–500 chậm rõ)
)
SEED = 42


def run_episode(model, level_cfg, model_name, seed=SEED):
    """Run 1 episode, collect frames + stats."""
    env = MazeEnv(config=copy.deepcopy(level_cfg))
    obs, _ = env.reset(seed=seed)

    frames = [render_frame(env, 0, 0.0, model_name)]
    total_r = 0.0
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(int(action))
        total_r += reward
        done = term or trunc
        frames.append(render_frame(env, env.agent.steps, total_r, model_name))

    return frames, info, total_r


def save_gif(frames, path, duration=GIF_DURATION):
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(frames) > 1:
        frames[0].save(
            str(path),
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=0,
        )
    else:
        frames[0].save(str(path))


DEMO_SEEDS = [42, 142, 242]


def _collect_jobs(output_path: Path):
    """Thu thập (model_type, level, ckpt_path). model_type dùng cho load_model (PPO/A2C/DQN)."""
    jobs = []
    # PPO / DQN đặt tên ppo_level_*.zip, dqn_level_*.zip ngay trong outputs/
    for lv in range(1, 10):
        ckpt = output_path / f"ppo_level_{lv}.zip"
        if ckpt.exists():
            jobs.append(("PPO", lv, ckpt))
    for lv in range(1, 5):
        ckpt = output_path / f"dqn_level_{lv}.zip"
        if ckpt.exists():
            jobs.append(("DQN", lv, ckpt))
    # Các thí nghiệm exp*: outputs/exp2_a2c/exp2_a2c_final.zip (chạy trên mọi level 1–9)
    for d in output_path.glob("exp*"):
        if not d.is_dir() or not d.name.startswith("exp"):
            continue
        exp_id = d.name
        load_type = model_type_for(exp_id)
        final_zip = d / f"{exp_id}_final.zip"
        if final_zip.exists():
            for lv in range(1, 10):
                jobs.append((load_type, lv, final_zip))
    # outputs/exp2_a2c_final.zip (file đặt ngay trong outputs/)
    for f in output_path.glob("exp*_final.zip"):
        if f in [j[2] for j in jobs]:
            continue
        exp_id = f.stem.replace("_final", "")
        load_type = model_type_for(exp_id)
        for lv in range(1, 10):
            jobs.append((load_type, lv, f))
    return jobs


def _run_one(
    model_type,
    level,
    ckpt_path,
    seeds,
    output_dir,
    summary,
    duration=GIF_DURATION,
    frame_skip=1,
    size_override=None,
):
    """size_override: dict optional với keys width, height, n_floors — ghi đè config level khi test."""
    level_cfg = copy.deepcopy(CURRICULUM[level])
    if size_override:
        if "width" in size_override:
            level_cfg["width"] = size_override["width"]
        if "height" in size_override:
            level_cfg["height"] = size_override["height"]
        if "n_floors" in size_override:
            level_cfg["n_floors"] = size_override["n_floors"]
    level_name = level_cfg["name"]
    label = ckpt_path.stem.replace("_final", "").replace(f"_level_{level}", "")
    try:
        model = load_model(model_type, ckpt_path)
    except Exception:
        logger.exception(
            "Failed to load %s for level %s (%s)", label, level, level_name
        )
        return
    for seed in seeds:
        print(f"  {label} L{level} {level_name} seed={seed} ... ", end="", flush=True)
        try:
            frames, info, total_r = run_episode(model, level_cfg, label, seed=seed)
            if frame_skip > 1:
                frames = frames[::frame_skip]
            win = info.get("win", False)
            steps = info.get("steps", len(frames) - 1)
            tag = "WIN" if win else "LOSE"
            gif_name = f"{label}_L{level}_{level_name}_seed{seed}_{tag}.gif"
            save_gif(frames, output_dir / gif_name, duration=duration)
            summary.append(
                {
                    "model": label,
                    "level": level,
                    "name": level_name,
                    "seed": seed,
                    "win": win,
                    "steps": steps,
                    "reward": round(total_r, 2),
                    "frames": len(frames),
                    "gif": gif_name,
                }
            )
            print(
                f"{tag} | steps={steps} | reward={total_r:+.2f} | {len(frames)} frames"
            )
        except Exception:
            logger.exception("GIF failed for %s, level %s, seed %s", label, level, seed)


def main():
    ap = argparse.ArgumentParser(
        description="Tạo GIF demo agent chơi từng level (PPO/DQN/A2C)."
    )
    ap.add_argument(
        "--exp",
        type=str,
        default=None,
        help="Chỉ chạy một exp (vd: exp2_a2c). Model: outputs/<exp>/<exp>_final.zip",
    )
    ap.add_argument(
        "--model",
        type=str,
        default=None,
        help="Đường dẫn file .zip model (vd: outputs/exp2_a2c/exp2_a2c_final.zip)",
    )
    ap.add_argument(
        "--level",
        type=int,
        default=None,
        choices=list(range(1, 10)),
        help="Chỉ chạy một level (1–9). Nếu không đặt thì chạy tất cả level.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Một seed (vd: 42). Nếu không đặt thì dùng 3 seed: 42, 142, 242.",
    )
    ap.add_argument(
        "--output",
        type=str,
        default=None,
        help="Thư mục lưu GIF (mặc định: outputs/demos)",
    )
    ap.add_argument(
        "--duration",
        type=int,
        default=GIF_DURATION,
        help=f"Ms mỗi frame (tăng → GIF chạy chậm hơn). Mặc định: {GIF_DURATION}",
    )
    ap.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        metavar="N",
        help="Chỉ lưu mỗi N frame (1=all, 2=half…). Mặc định: 1",
    )
    ap.add_argument(
        "--width",
        type=int,
        default=None,
        metavar="W",
        help="Ghi đè chiều rộng map (số ô) khi test. Không đặt = dùng theo level.",
    )
    ap.add_argument(
        "--height",
        type=int,
        default=None,
        metavar="H",
        help="Ghi đè chiều cao map (số ô) khi test. Không đặt = dùng theo level.",
    )
    ap.add_argument(
        "--n-floors",
        type=int,
        default=None,
        metavar="F",
        help="Ghi đè số tầng map khi test. Không đặt = dùng theo level.",
    )
    args = ap.parse_args()

    args.frame_skip = max(args.frame_skip, 1)

    size_override = {}
    if args.width is not None:
        size_override["width"] = args.width
    if args.height is not None:
        size_override["height"] = args.height
    if args.n_floors is not None:
        size_override["n_floors"] = args.n_floors
    size_override = size_override if size_override else None

    output_path = OUTPUTS
    out_dir = Path(args.output).resolve() if args.output else DEMOS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [args.seed] if args.seed is not None else DEMO_SEEDS
    duration = args.duration
    frame_skip = args.frame_skip

    # Chế độ một lần chạy: --exp hoặc --model
    if args.exp or args.model:
        if args.model:
            p = Path(args.model).resolve()
            if not p.exists():
                print(f"Không tìm thấy: {p}")
                return
            model_type = model_type_for(p.name)
            levels = [args.level] if args.level is not None else list(range(1, 10))
            jobs = [(model_type, lv, p) for lv in levels]
        else:
            # --exp exp2_a2c
            exp_id = args.exp
            try:
                final_zip, model_type = resolve_model(exp_id)
            except FileNotFoundError as error:
                print(error)
                return
            levels = [args.level] if args.level is not None else list(range(1, 10))
            jobs = [(model_type, lv, final_zip) for lv in levels]
        summary = []
        for mt, lv, ckpt in jobs:
            _run_one(
                mt,
                lv,
                ckpt,
                seeds,
                out_dir,
                summary,
                duration=duration,
                frame_skip=frame_skip,
                size_override=size_override,
            )
        if summary:
            print(f"\nGIFs saved to: {out_dir}")
        return

    # Chế độ mặc định: quét tất cả
    jobs = _collect_jobs(output_path)
    total_gifs = len(jobs) * len(seeds)
    print(
        f"Generating {total_gifs} GIF demos ({len(jobs)} checkpoints × {len(seeds)} seeds)...\n"
    )
    summary = []
    for model_type, level, ckpt_path in jobs:
        _run_one(
            model_type,
            level,
            ckpt_path,
            seeds,
            out_dir,
            summary,
            duration=duration,
            frame_skip=frame_skip,
            size_override=size_override,
        )

    print(f"\n{'=' * 75}")
    print(
        f"{'Model':<12} {'Lv':>2} {'Name':<12} {'Seed':>5} {'Result':>6} {'Steps':>6} {'Reward':>8}"
    )
    print(f"{'-' * 75}")
    current_key = None
    for s in summary:
        key = (s["model"], s["level"])
        if key != current_key:
            if current_key is not None:
                wins = [
                    x
                    for x in summary
                    if (x["model"], x["level"]) == current_key and x.get("win")
                ]
                total = [x for x in summary if (x["model"], x["level"]) == current_key]
                print(f"{'':>32} win rate: {len(wins)}/{len(total)}")
            current_key = key
        tag = "WIN" if s["win"] else "LOSE"
        print(
            f"{s['model']:<12} {s['level']:>2} {s['name']:<12} {s['seed']:>5} {tag:>6} {s['steps']:>6} {s['reward']:>+8.2f}"
        )
    if current_key:
        wins = [
            x
            for x in summary
            if (x["model"], x["level"]) == current_key and x.get("win")
        ]
        total = [x for x in summary if (x["model"], x["level"]) == current_key]
        print(f"{'':>32} win rate: {len(wins)}/{len(total)}")
    print(f"{'=' * 75}")
    print(f"\nGIFs saved to: {out_dir}")


if __name__ == "__main__":
    main()

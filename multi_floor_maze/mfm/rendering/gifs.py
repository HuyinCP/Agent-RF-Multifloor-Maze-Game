"""Generate low-FPS pixel-art GIF rollouts of trained agents.

Usage (from multi_floor_maze/):
  python -m mfm.rendering.gifs --model m14 --scenario L09_S0009 --label m14 --seed 0
  python -m mfm.rendering.gifs --exp exp2_a2c --level 5
"""

import argparse
import copy
import json
import logging
import re
from pathlib import Path

import numpy as np
from PIL import Image

from mfm.config.curriculum import CURRICULUM
from mfm.env import MazeEnv
from mfm.models.checkpoints import load_model, model_type_for, resolve_checkpoint, resolve_model
from mfm.paths import DEMOS_DIR, OUTPUTS
from mfm.rendering.renderer import render_frame

logger = logging.getLogger(__name__)

# Low FPS (~2.6 FPS) so every single decision and combat step is easy to follow.
GIF_DURATION = 380
FIRST_FRAME_HOLD = 700
FINAL_FRAME_HOLD = 1900
SEED = 42


def _build_global_palette(frames: list[Image.Image], floors_seen: list[int] | None = None, colors: int = 256) -> Image.Image:
    """Build a shared 256-color palette covering every visited floor and terminal frame."""
    n = len(frames)
    idxs = {0, n - 1}
    if floors_seen and len(floors_seen) == n:
        seen: set[int] = set()
        for i, fl in enumerate(floors_seen):
            if fl not in seen:
                seen.add(fl)
                idxs.add(i)
    slots = max(1, min(8, n) - 1)
    for i in range(min(8, n)):
        idxs.add(int(i * (n - 1) / slots))
    chosen = sorted(idxs)[:12]
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(chosen)))
    for row, idx in enumerate(chosen):
        strip.paste(frames[idx], (0, row * h))
    return strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)


def _frame_durations(n_frames: int, step_ms: int) -> list[int] | int:
    if n_frames <= 1:
        return step_ms
    if n_frames == 2:
        return [max(FIRST_FRAME_HOLD, step_ms), max(FINAL_FRAME_HOLD, step_ms)]
    return [max(FIRST_FRAME_HOLD, step_ms)] + [step_ms] * (n_frames - 2) + [max(FINAL_FRAME_HOLD, step_ms)]


def run_episode(model, level_cfg, model_name, seed=SEED):
    """Run one procedural episode and collect rendered frames."""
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


def save_gif(frames, path, duration=GIF_DURATION, *, floors_seen=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(frames) > 1:
        if frames[0].mode != "P":
            palette = _build_global_palette(frames, floors_seen=floors_seen, colors=256)
            frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
        durations = duration if isinstance(duration, list) else _frame_durations(len(frames), int(duration))
        frames[0].save(
            str(path),
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
    else:
        frames[0].save(str(path))


def save_scenario_demo(args):
    """Render a fixed dataset episode with exact benchmark action selection."""
    from mfm.evaluation.benchmark import _wrap_eval_env, rollout_episode

    meta = resolve_checkpoint(args.model)
    checkpoint = meta["path"]
    model = load_model(meta["model_type"], checkpoint) if checkpoint is not None else None
    label = args.label or meta["label"].lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", label):
        raise ValueError("Use lowercase letters, digits, underscores or hyphens in --label")
    reranker = None
    frame_stack = meta.get("frame_stack", 1)
    action_mask = meta.get("action_mask", False)
    enemy_aware_shoot = meta.get("enemy_aware_shoot", False)
    if args.risk_head:
        from mfm.models.action_risk import ActionRiskReranker, load_action_risk_head

        head = load_action_risk_head(args.risk_head)
        if head.frame_stack != frame_stack:
            raise ValueError("Checkpoint frame stack does not match the action-risk head")
        reranker = ActionRiskReranker(head, args.risk_strength)
    env = _wrap_eval_env(
        MazeEnv(dataset=args.dataset, split=args.split, scenario_id=args.scenario),
        frame_stack=frame_stack,
        action_mask=action_mask,
        enemy_aware_shoot=enemy_aware_shoot,
    )
    frames: list[Image.Image] = []
    floors_seen: list[int] = []
    hud_title = label.replace("_", " ").upper()

    def capture_frame(base, total, terminal):
        steps = base.agent.steps
        if terminal or steps % args.frame_skip == 0:
            frames.append(render_frame(base, steps, total, hud_title))
            floors_seen.append(int(base.agent.floor))

    try:
        seed = args.seed if args.seed is not None else 0
        episode = rollout_episode(
            model,
            env,
            seed=seed,
            rng=np.random.default_rng(seed),
            action_mask=action_mask,
            enemy_aware_shoot=enemy_aware_shoot,
            recurrent=meta.get("recurrent", False),
            d4_tta=args.d4_tta,
            action_reranker=reranker,
            on_frame=capture_frame,
        )
    finally:
        env.close()

    filename = f"{label}.gif"
    destination = Path(args.output) if args.output else DEMOS_DIR
    durations = _frame_durations(len(frames), args.duration)
    save_gif(frames, destination / filename, duration=durations, floors_seen=floors_seen)
    return {
        "label": label,
        "dataset": args.dataset,
        "split": args.split,
        "scenario_id": episode["scenario_id"],
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_seed": meta.get("seed"),
        "rollout_seed": seed,
        "d4_tta": args.d4_tta,
        **(
            {
                "risk_head": str(args.risk_head),
                "risk_strength": args.risk_strength,
                "risk_gate_steps": episode["risk_gate_steps"],
                "risk_action_changes": episode["risk_action_changes"],
            }
            if args.risk_head
            else {}
        ),
        "outcome": episode["outcome"],
        "steps": episode["steps"],
        "frame_skip": args.frame_skip,
        "duration_ms": args.duration,
        "frames": len(frames),
        "gif": filename,
    }


DEMO_SEEDS = [42, 142, 242]


def _collect_jobs(output_path: Path):
    """Collect (model_type, level, ckpt_path) tuples under outputs/."""
    jobs = []
    for lv in range(1, 10):
        ckpt = output_path / f"ppo_level_{lv}.zip"
        if ckpt.exists():
            jobs.append(("PPO", lv, ckpt))
    for lv in range(1, 5):
        ckpt = output_path / f"dqn_level_{lv}.zip"
        if ckpt.exists():
            jobs.append(("DQN", lv, ckpt))
    for d in output_path.glob("exp*"):
        if not d.is_dir() or not d.name.startswith("exp"):
            continue
        exp_id = d.name
        load_type = model_type_for(exp_id)
        final_zip = d / f"{exp_id}_final.zip"
        if final_zip.exists():
            for lv in range(1, 10):
                jobs.append((load_type, lv, final_zip))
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
    level_cfg = copy.deepcopy(CURRICULUM[level])
    if size_override:
        for key in ("width", "height", "n_floors"):
            if key in size_override:
                level_cfg[key] = size_override[key]
    level_name = level_cfg["name"]
    label = ckpt_path.stem.replace("_final", "").replace(f"_level_{level}", "")
    try:
        model = load_model(model_type, ckpt_path)
    except Exception:
        logger.exception("Failed to load %s for level %s (%s)", label, level, level_name)
        return
    for seed in seeds:
        print(f"  {label} L{level} {level_name} seed={seed} ... ", end="", flush=True)
        try:
            frames, info, total_r = run_episode(model, level_cfg, label, seed=seed)
            if frame_skip > 1:
                frames = [f for i, f in enumerate(frames) if i == len(frames) - 1 or i % frame_skip == 0]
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
            print(f"{tag} | steps={steps} | reward={total_r:+.2f} | {len(frames)} frames")
        except Exception:
            logger.exception("GIF failed for %s, level %s, seed %s", label, level, seed)


def main():
    ap = argparse.ArgumentParser(description="Generate low-FPS pixel-art GIF demos of maze agents.")
    ap.add_argument("--exp", type=str, default=None, help="Run a single baseline experiment (e.g., exp2_a2c)")
    ap.add_argument("--model", type=str, default=None, help="Checkpoint .zip/.pt, run directory, or method alias")
    ap.add_argument("--level", type=int, default=None, choices=list(range(1, 10)), help="Single level (1-9)")
    ap.add_argument("--seed", type=int, default=None, help="Single seed (default: 42, 142, 242)")
    ap.add_argument("--output", type=str, default=None, help="Output directory (default: outputs/demos)")
    ap.add_argument("--duration", type=int, default=GIF_DURATION, help=f"Frame duration in ms (default: {GIF_DURATION})")
    ap.add_argument("--frame-skip", type=int, default=1, metavar="N", help="Keep every Nth frame (default: 1)")
    ap.add_argument("--width", type=int, default=None, metavar="W", help="Override procedural map width")
    ap.add_argument("--height", type=int, default=None, metavar="H", help="Override procedural map height")
    ap.add_argument("--n-floors", type=int, default=None, metavar="F", help="Override procedural floor count")
    ap.add_argument("--scenario", help="Render one fixed dataset scenario using benchmark inference")
    ap.add_argument("--dataset", default="maze_v1")
    ap.add_argument("--split", choices=("train", "validation", "test"), default="test")
    ap.add_argument("--label", help="Filename and HUD label for --scenario")
    ap.add_argument("--d4-tta", action="store_true", help="Render --scenario using 8-fold D4 inference")
    ap.add_argument("--risk-head", type=Path, help="Action risk head for a masked --scenario rollout")
    ap.add_argument("--risk-strength", type=float, default=0.0)
    args = ap.parse_args()

    args.frame_skip = max(args.frame_skip, 1)
    if args.scenario:
        if args.duration < 1:
            ap.error("--duration must be positive")
        if not args.model or args.exp or any(
            arg is not None for arg in (args.level, args.width, args.height, args.n_floors)
        ):
            ap.error("--scenario requires --model and obtains its level and dimensions from the dataset")
        if args.risk_head and args.d4_tta:
            ap.error("--risk-head requires 1x inference")
        if args.risk_strength and not args.risk_head:
            ap.error("--risk-strength requires --risk-head")
        print(json.dumps(save_scenario_demo(args), ensure_ascii=False))
        return
    if args.d4_tta or args.label or args.risk_head or args.risk_strength:
        ap.error("--d4-tta, --label and risk options require --scenario")

    size_override = {}
    if args.width is not None:
        size_override["width"] = args.width
    if args.height is not None:
        size_override["height"] = args.height
    if args.n_floors is not None:
        size_override["n_floors"] = args.n_floors
    size_override = size_override or None

    output_path = OUTPUTS
    out_dir = Path(args.output).resolve() if args.output else DEMOS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed] if args.seed is not None else DEMO_SEEDS

    if args.exp or args.model:
        if args.model:
            p = Path(args.model).resolve()
            if not p.exists():
                print(f"Not found: {p}")
                return
            model_type = model_type_for(p.name)
            levels = [args.level] if args.level is not None else list(range(1, 10))
            jobs = [(model_type, lv, p) for lv in levels]
        else:
            try:
                final_zip, model_type = resolve_model(args.exp)
            except FileNotFoundError as error:
                print(error)
                return
            levels = [args.level] if args.level is not None else list(range(1, 10))
            jobs = [(model_type, lv, final_zip) for lv in levels]
        summary = []
        for mt, lv, ckpt in jobs:
            _run_one(
                mt, lv, ckpt, seeds, out_dir, summary,
                duration=args.duration, frame_skip=args.frame_skip, size_override=size_override,
            )
        if summary:
            print(f"\nGIFs saved to: {out_dir}")
        return

    jobs = _collect_jobs(output_path)
    total_gifs = len(jobs) * len(seeds)
    print(f"Generating {total_gifs} GIF demos ({len(jobs)} checkpoints x {len(seeds)} seeds)...\n")
    summary = []
    for model_type, level, ckpt_path in jobs:
        _run_one(
            model_type, level, ckpt_path, seeds, out_dir, summary,
            duration=args.duration, frame_skip=args.frame_skip, size_override=size_override,
        )
    print(f"\nGIFs saved to: {out_dir}")


if __name__ == "__main__":
    main()

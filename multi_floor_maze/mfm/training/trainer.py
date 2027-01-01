"""Shared curriculum loop for standalone and experiment runs."""

import copy
import time

from mfm.config.curriculum import CURRICULUM
from mfm.config.training import CURRICULUM_PLAN, TrainingRun
from mfm.evaluation.evaluator import evaluate
from mfm.models.builders import build_model
from mfm.paths import OUTPUTS
from mfm.training.callbacks import LogCallback
from mfm.training.env_factory import make_vec_env


def train(prefix: str, run: TrainingRun):
    """Train each stage with at most one retry, preserving baseline-specific settings."""
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    print(f"Training {prefix} on {run.device}")

    first_cfg = copy.deepcopy(CURRICULUM[CURRICULUM_PLAN[0]["level"]])
    data = {"dataset": run.dataset} if run.dataset else {}
    vec_env = make_vec_env(first_cfg, **data, level=CURRICULUM_PLAN[0]["level"])
    model = build_model(vec_env, run)

    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"Params: {n_params:,}")

    for stage in CURRICULUM_PLAN:
        level = stage["level"]
        timesteps = stage["timesteps"]
        mastery = stage["mastery"]
        level_cfg = copy.deepcopy(CURRICULUM[level])
        level_name = level_cfg.get("name", f"L{level}")

        print(
            f"\n--- Level {level} {level_name} | {timesteps:,} steps | mastery {mastery:.0%} ---"
        )
        vec_env = make_vec_env(level_cfg, **data, level=level)
        model.set_env(vec_env)

        t0 = time.time()
        model.learn(
            total_timesteps=timesteps, callback=LogCallback(), reset_num_timesteps=False
        )
        elapsed = time.time() - t0

        mean_r, win_rate = evaluate(
            model, level_cfg, n_episodes=30, **data, level=level
        )
        print(f"  Done {elapsed:.0f}s | reward={mean_r:.2f} | win={win_rate:.1%}")

        ckpt = OUTPUTS / f"{prefix}_level_{level}.zip"
        model.save(ckpt)

        if win_rate < mastery:
            extra = 200_000 if run.fixed_retry else min(timesteps, 200_000)
            print(f"  Below mastery, +{extra:,} steps")
            model.learn(
                total_timesteps=extra, callback=LogCallback(), reset_num_timesteps=False
            )
            mean_r2, wr2 = evaluate(
                model, level_cfg, n_episodes=30, **data, level=level
            )
            print(f"  Retry: reward={mean_r2:.2f} | win={wr2:.1%}")
            model.save(ckpt)

    final_path = OUTPUTS / f"{prefix}_final.zip"
    if not run.save_after_evaluation:
        model.save(final_path)

    print("\nFinal eval:")
    for stage in CURRICULUM_PLAN:
        level = stage["level"]
        cfg = copy.deepcopy(CURRICULUM[level])
        mr, wr = evaluate(model, cfg, n_episodes=30, **data, level=level)
        print(f"  L{level:>2d} {cfg['name']:<12s} | reward={mr:>7.2f} | win={wr:.1%}")
    if run.save_after_evaluation:
        model.save(final_path)
    print(f"Saved: {final_path}")
    return final_path

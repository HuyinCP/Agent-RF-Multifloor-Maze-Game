"""Train on fixed, equal per-level budgets and promote validated policies."""

import argparse
import json
import math
import os
import shutil
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

from stable_baselines3.common.vec_env import VecNormalize

from mfm.config.curriculum import CURRICULUM
from mfm.config.training import (
    A2C_ROLLOUT_STEPS, CURRICULUM_PLAN, N_ENVS, PPO_ROLLOUT_STEPS, TrainingRun,
)
from mfm.evaluation.evaluator import evaluation_episodes
from mfm.models.builders import build_model
from mfm.paths import OUTPUTS
from mfm.training.callbacks import LogCallback, episode_metrics
from mfm.training.env_factory import make_vec_env


def publish_file(source, dest):
    """Publish a complete file, including on systems without symbolic links."""
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        pending = Path(temp) / dest.name
        try:
            os.link(source, pending)
        except OSError:
            shutil.copyfile(source, pending)
        pending.replace(dest)


def publish_checkpoint(checkpoint, model_path):
    publish_file(checkpoint / "vecnormalize.pkl", model_path.with_suffix(".vecnormalize.pkl"))
    publish_file(checkpoint / "model.zip", model_path)


def write_report(directory, report):
    pending = directory / "summary.tmp"
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(directory / "summary.json")


def validate_policy(model, run, level):
    results = evaluation_episodes(
        model, CURRICULUM[level], n_episodes=None, dataset=run.dataset, level=level
    )
    episodes = [episode_metrics(info) for _, info in results]
    count = len(episodes)
    outcomes = {
        name: sum(row["outcome"] == name for row in episodes)
        for name in ("win", "death", "timeout")
    }
    metrics = {
        "wins": outcomes["win"], "n_maps": count, "win_rate": outcomes["win"] / count,
        "outcomes": outcomes, "mean_return_raw": sum(r for r, _ in results) / count,
        "episodes": episodes,
    }
    for key, rate in (("doors_opened", "opened_door_rate"),
                      ("keys_collected", "collected_key_rate"),
                      ("floor_changes", "changed_floor_rate")):
        metrics[rate] = sum(row[key] > 0 for row in episodes) / count
    return metrics


def train(prefix: str, run: TrainingRun):
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=OUTPUTS, prefix=f"{prefix}_run_"))
    print(f"Training {prefix} on {run.device}. Artifacts: {directory}")
    report = {"config": asdict(run), "status": "running", "levels": []}
    if run.dataset is not None:
        report["config"]["dataset"] = str(run.dataset)
    write_report(directory, report)
    previous = None
    total = 0
    # Both on-policy algorithms must collect complete rollouts.
    block = N_ENVS * math.lcm(PPO_ROLLOUT_STEPS, A2C_ROLLOUT_STEPS)
    for stage in CURRICULUM_PLAN:
        level = stage["level"]
        cfg = CURRICULUM[level]
        folder = directory / f"level_{level}"
        folder.mkdir()
        base = make_vec_env(
            cfg,
            level=level,
            dataset=run.dataset,
            normalize=False,
            seed=run.seed or 0,
            max_per_level=run.max_train_per_level,
        )
        if previous is None:
            vec = VecNormalize(base, norm_obs=False, norm_reward=True, gamma=run.gamma)
            model = build_model(vec, run)
        else:
            vec = VecNormalize.load(previous / "vecnormalize.pkl", base)
            model = type(model).load(previous / "model.zip", env=vec, device=run.device)
            model.num_timesteps = total

        blocks = math.ceil(stage["timesteps"] / block)
        chunks = [n * block for n in (blocks // 2, blocks - blocks // 2) if n]
        row = dict(level=level, target=stage["mastery"], budget=sum(chunks), evaluations=[])
        report["levels"].append(row)
        best_score = None
        try:
            with (folder / "episodes.jsonl").open("w") as stream:
                callback = LogCallback(stream=stream, level=level)
                for index, budget in enumerate(chunks, start=1):
                    model.learn(total_timesteps=budget, callback=callback, reset_num_timesteps=False)
                    total = model.num_timesteps
                    metrics = validate_policy(model, run, level)
                    score = (metrics["win_rate"], metrics["mean_return_raw"])
                    checkpoint = folder / f"eval_{index}"
                    checkpoint.mkdir()
                    model.save(checkpoint / "model.zip")
                    vec.save(checkpoint / "vecnormalize.pkl")
                    if best_score is None or score >= best_score:
                        best_score = score
                        best = checkpoint
                    metrics.update(checkpoint=checkpoint.name, timesteps=total)
                    row["evaluations"].append(metrics)
                    write_report(directory, report)
                    print(f"  L{level} step={total} validation={metrics['wins']}/{metrics['n_maps']} "
                          f"return={score[1]:.2f}")
        finally:
            vec.close()
        previous = best
        publish_checkpoint(best, folder / "best.zip")
        publish_checkpoint(checkpoint, folder / "last.zip")
        row.update(best=best.name, last=checkpoint.name,
                   mastered=best_score[0] >= stage["mastery"])
        publish_file(checkpoint / "model.zip", OUTPUTS / f"{prefix}_level_{level}.zip")
        if not row["mastered"]:
            report["status"] = "mastery_not_reached"
            write_report(directory, report)
            print(f"Stopped at level {level}: mastery {stage['mastery']:.0%} not reached.")
            return previous / "model.zip"
        write_report(directory, report)

    model = type(model).load(previous / "model.zip", device=run.device)
    report["final_validation"] = {}
    for stage in CURRICULUM_PLAN:
        level = stage["level"]
        report["final_validation"][level] = validate_policy(model, run, level)
    final = directory / "final.zip"
    publish_checkpoint(previous, final)
    publish_file(final, OUTPUTS / f"{prefix}_final.zip")
    report["status"] = "completed"
    write_report(directory, report)
    print(f"Completed. Selected model: {final}")
    return final


def add_run_options(parser):
    parser.add_argument("--dataset", help="Stored dataset name or directory")
    parser.add_argument("--seed", type=int, nargs="+", help="One or more training seeds (default 0)")
    parser.add_argument("--device", help="cpu, cuda, or auto")
    parser.add_argument(
        "--max-train-per-level",
        type=int,
        default=None,
        help="Optional cap on training scenarios per level (for data-scaling studies)",
    )


def train_from_options(name, template, args):
    if args.dataset:
        name += f"_{Path(args.dataset).name}"
    if getattr(args, "max_train_per_level", None) is not None:
        name += f"_n{args.max_train_per_level}"
    for seed in args.seed or [0]:
        run = replace(
            template,
            seed=seed,
            device=args.device or template.device,
            dataset=args.dataset,
            max_train_per_level=getattr(args, "max_train_per_level", None),
        )
        prefix = f"{name}_s{seed}" if args.seed is not None else name
        train(prefix, run)


def baseline_main(algorithm):
    parser = argparse.ArgumentParser(description=f"Train the {algorithm.upper()} baseline")
    add_run_options(parser)
    return train_from_options(algorithm, TrainingRun(algorithm), parser.parse_args())

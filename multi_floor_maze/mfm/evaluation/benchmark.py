"""Benchmark trained policies and random baselines on dataset splits and unseen maps.

Usage:
  python -m mfm.evaluation.benchmark --dataset maze_v1 --split test \
      --models random outputs/ppo_maze_v1_s0_run_xxx --procedural-maps 30
"""

import argparse
import copy
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from mfm.config.curriculum import CURRICULUM
from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.env.wrappers import (
    D4_SYMMETRIES,
    ActionMaskWrapper,
    FrameStackDictWrapper,
    compute_action_mask,
    transform_mask_d4,
    transform_obs_d4,
)
from mfm.generation.cellular_automata import generate_ca_map
from mfm.models.checkpoints import load_model, model_type_for
from mfm.paths import EVALS_DIR


def resolve_checkpoint(spec):
    """Resolve 'random', a .zip checkpoint, or a training run directory."""
    if spec == "random":
        return {"label": "random", "model_type": None, "path": None, "run_status": "baseline"}
    path = Path(spec)
    if path.is_dir():
        summary_path = path / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        algo = summary.get("config", {}).get("algorithm")
        algo_map = {
            "ppo": "PPO",
            "a2c": "A2C",
            "dqn": "DQN",
            "maskable_ppo": "MaskablePPO",
            "recurrent_ppo": "RecurrentPPO",
            "sota_spo": "SOTA_SPO",
            "sota_pqn": "SOTA_PQN",
        }
        mtype = algo_map.get(algo.lower(), algo.upper()) if algo else model_type_for(path.name)
        status = summary.get("status", "unknown")
        final_zip = path / "final.zip"
        final_pt = path / "final.pt"
        if final_pt.is_file():
            ckpt = final_pt
            stage_tag = "final"
        elif final_zip.is_file():
            ckpt = final_zip
            stage_tag = "final"
        else:
            levels = summary.get("levels", [])
            mastered = [row["level"] for row in levels if row.get("mastered")]
            if mastered:
                lvl = max(mastered)
                ckpt = path / f"level_{lvl}" / "best.zip"
                stage_tag = f"level_{lvl}_best_mastered"
            elif levels:
                lvl = max(row["level"] for row in levels)
                ckpt = path / f"level_{lvl}" / "best.zip"
                stage_tag = f"level_{lvl}_best"
            else:
                ckpts = sorted(list(path.glob("*.pt")) + list(path.glob("*.zip")))
                if not ckpts:
                    raise FileNotFoundError(f"No checkpoints found in {path}")
                ckpt = ckpts[-1]
                stage_tag = ckpt.stem
        return {
            "label": path.name,
            "model_type": mtype,
            "path": ckpt,
            "run_status": status,
            "checkpoint_tag": stage_tag,
            "seed": summary.get("config", {}).get("seed"),
            "algorithm": algo,
            "frame_stack": int(summary.get("frame_stack", 1)),
            "action_mask": bool(summary.get("action_mask", mtype == "MaskablePPO")),
            "enemy_aware_shoot": bool(summary.get("enemy_aware_shoot", False)),
            "recurrent": bool(summary.get("recurrent", mtype == "RecurrentPPO")),
            "highest_mastered_level": max(
                (row["level"] for row in summary.get("levels", []) if row.get("mastered")),
                default=0,
            ),
        }
    if path.is_file() and path.suffix in (".zip", ".pt"):
        return {
            "label": path.stem,
            "model_type": model_type_for(path.name),
            "path": path,
            "run_status": "checkpoint",
            "checkpoint_tag": path.stem,
        }
    raise FileNotFoundError(f"Cannot resolve model specification: {spec}")


def _wrap_eval_env(env, *, frame_stack=1, action_mask=False, enemy_aware_shoot=False):
    if frame_stack and frame_stack > 1:
        env = FrameStackDictWrapper(env, n_stack=frame_stack)
    if action_mask:
        env = ActionMaskWrapper(env, enemy_aware_shoot=enemy_aware_shoot)
    return env


def _predict_probs_any(model, obs, *, state=None, episode_start=None, masks=None, action_mask=False):
    """Return (probs_10, next_state) for either custom SOTA adapters or SB3 policies."""
    if hasattr(model, "predict_probs"):
        return model.predict_probs(
            obs,
            state=state,
            episode_start=episode_start,
            action_masks=masks if action_mask else None,
        )
    import torch

    with torch.no_grad():
        obs_t, _ = model.policy.obs_to_tensor(obs)
        if action_mask and masks is not None:
            dist = model.policy.get_distribution(obs_t, action_masks=np.asarray(masks, dtype=bool)[None])
        else:
            dist = model.policy.get_distribution(obs_t)
        probs = dist.distribution.probs.squeeze(0).detach().cpu().numpy()
    return probs, state


def rollout_episode(
    model,
    env,
    *,
    options=None,
    seed=None,
    rng=None,
    deterministic=True,
    action_mask=False,
    enemy_aware_shoot=False,
    recurrent=False,
    d4_tta=False,
):
    """Run one episode and collect detailed outcome, return, efficiency and progress metrics."""
    obs, _ = env.reset(seed=seed, options=options)
    base = env.unwrapped
    total = 0.0
    stationary = 0
    lstm_states = None
    tta_states = [None] * 8
    episode_start = np.ones((1,), dtype=bool)
    while True:
        before = (base.agent.x, base.agent.y, base.agent.floor)
        if model is None:
            action = int(rng.integers(env.action_space.n)) if rng is not None else int(env.action_space.sample())
        elif d4_tta:
            masks = compute_action_mask(base, enemy_aware_shoot=enemy_aware_shoot) if action_mask else np.ones(10, dtype=bool)
            canon_probs = np.zeros(10, dtype=np.float64)
            for s in range(8):
                obs_s = transform_obs_d4(obs, s)
                mask_s = transform_mask_d4(masks, s)
                probs_s, tta_states[s] = _predict_probs_any(
                    model,
                    obs_s,
                    state=tta_states[s],
                    episode_start=episode_start,
                    masks=mask_s,
                    action_mask=action_mask,
                )
                env_to_aug = D4_SYMMETRIES[s][2]
                for a_env, a_aug in enumerate(env_to_aug):
                    canon_probs[a_env] += float(probs_s[a_aug])
            if action_mask:
                canon_probs = np.where(masks, canon_probs, -1.0)
            action = int(np.argmax(canon_probs))
            episode_start = np.zeros((1,), dtype=bool)
        elif recurrent and action_mask:
            masks = compute_action_mask(base, enemy_aware_shoot=enemy_aware_shoot)
            action, lstm_states = model.predict(
                obs, state=lstm_states, episode_start=episode_start, action_masks=masks, deterministic=deterministic
            )
            action = int(action)
            episode_start = np.zeros((1,), dtype=bool)
        elif recurrent:
            action, lstm_states = model.predict(
                obs, state=lstm_states, episode_start=episode_start, deterministic=deterministic
            )
            action = int(action)
            episode_start = np.zeros((1,), dtype=bool)
        elif action_mask:
            masks = compute_action_mask(base, enemy_aware_shoot=enemy_aware_shoot)
            action, _ = model.predict(obs, action_masks=masks, deterministic=deterministic)
            action = int(action)
        else:
            action, _ = model.predict(obs, deterministic=deterministic)
            action = int(action)
        obs, reward, term, trunc, info = env.step(action)
        total += float(reward)
        after = (base.agent.x, base.agent.y, base.agent.floor)
        stationary += int(before == after)
        if term or trunc:
            steps = max(1, int(info["steps"]))
            return {
                "scenario_id": info.get("scenario_id"),
                "layout_id": info.get("layout_id"),
                "outcome": info["outcome"],
                "win": bool(info["win"]),
                "truncated": bool(trunc),
                "steps": int(info["steps"]),
                "max_steps": int(base.max_steps),
                "episode_return_raw": float(total),
                "max_theoretical_reward": float(info.get("max_theoretical_reward", 0.0)),
                "visited_tiles": int(info["explored"]),
                "keys_collected": int(info["keys_collected"]),
                "doors_opened": int(info["doors_opened"]),
                "floor_changes": int(info["floor_changes"]),
                "stationary_ratio": float(stationary / steps),
            }


def aggregate_episodes(episodes):
    """Aggregate per-episode dictionaries into level or overall summary statistics."""
    n = len(episodes)
    if n == 0:
        return {"n_maps": 0}
    outcomes = {
        k: sum(1 for e in episodes if e["outcome"] == k)
        for k in ("win", "death", "timeout")
    }
    returns = [e["episode_return_raw"] for e in episodes]
    steps = [e["steps"] for e in episodes]
    win_steps = [e["steps"] for e in episodes if e["win"]]
    spls = [e["spl"] for e in episodes if e.get("spl") is not None]
    ratios = [e["step_ratio"] for e in episodes if e.get("step_ratio") is not None]
    summary = {
        "n_maps": n,
        "outcomes": outcomes,
        "win_rate": float(outcomes["win"] / n),
        "death_rate": float(outcomes["death"] / n),
        "timeout_rate": float(outcomes["timeout"] / n),
        "mean_return_raw": float(np.mean(returns)),
        "std_return_raw": float(np.std(returns)),
        "mean_steps": float(np.mean(steps)),
        "mean_win_steps": float(np.mean(win_steps)) if win_steps else None,
        "mean_spl": float(np.mean(spls)) if spls else None,
        "mean_step_ratio": float(np.mean(ratios)) if ratios else None,
        "mean_visited_tiles": float(np.mean([e["visited_tiles"] for e in episodes])),
        "collected_key_rate": float(np.mean([e["keys_collected"] > 0 for e in episodes])),
        "opened_door_rate": float(np.mean([e["doors_opened"] > 0 for e in episodes])),
        "changed_floor_rate": float(np.mean([e["floor_changes"] > 0 for e in episodes])),
        "mean_stationary_ratio": float(np.mean([e["stationary_ratio"] for e in episodes])),
    }
    return summary


def benchmark_dataset(
    model,
    dataset="maze_v1",
    split="test",
    levels=None,
    seed=0,
    deterministic=True,
    frame_stack=1,
    action_mask=False,
    enemy_aware_shoot=False,
    recurrent=False,
    d4_tta=False,
):
    """Evaluate one policy on every scenario in the chosen dataset split."""
    ds = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
    rng = np.random.default_rng(seed)
    target_levels = sorted(levels) if levels is not None else sorted(CURRICULUM.keys())
    per_level = {}
    all_episodes = []
    for level in target_levels:
        ids = ds.ids(split=split, level=level)
        if not ids:
            continue
        env = _wrap_eval_env(
            MazeEnv(dataset=ds, split=split, level=level),
            frame_stack=frame_stack,
            action_mask=action_mask,
            enemy_aware_shoot=enemy_aware_shoot,
        )
        level_eps = []
        try:
            for sid in ids:
                sc = ds.load(sid)
                sol_len = len(sc.solution)
                ep = rollout_episode(
                    model,
                    env,
                    options={"scenario_id": sid},
                    rng=rng,
                    deterministic=deterministic,
                    action_mask=action_mask,
                    enemy_aware_shoot=enemy_aware_shoot,
                    recurrent=recurrent,
                    d4_tta=d4_tta,
                )
                ep["level"] = level
                ep["solution_length"] = sol_len
                if sol_len > 0:
                    ep["spl"] = float(sol_len / max(ep["steps"], sol_len)) if ep["win"] else 0.0
                    ep["step_ratio"] = float(ep["steps"] / sol_len) if ep["win"] else None
                else:
                    ep["spl"] = None
                    ep["step_ratio"] = None
                level_eps.append(ep)
                all_episodes.append(ep)
        finally:
            env.close()
        per_level[str(level)] = {
            **aggregate_episodes(level_eps),
            "level": level,
            "name": CURRICULUM[level].get("name", f"L{level}"),
        }
    return {
        "source": "dataset",
        "dataset": str(ds.path.name),
        "split": split,
        "overall": aggregate_episodes(all_episodes),
        "per_level": per_level,
        "episodes": all_episodes,
    }


def benchmark_procedural(
    model,
    levels=None,
    n_maps=30,
    seed_base=20000,
    seed=0,
    deterministic=True,
    map_generator=None,
    source_name="procedural_bsp",
    frame_stack=1,
    action_mask=False,
    enemy_aware_shoot=False,
    recurrent=False,
    d4_tta=False,
):
    """Evaluate one policy on freshly generated unseen maps (BSP or alternate OOD generator)."""
    rng = np.random.default_rng(seed)
    target_levels = sorted(levels) if levels is not None else sorted(CURRICULUM.keys())
    per_level = {}
    all_episodes = []
    for level in target_levels:
        cfg = copy.deepcopy(CURRICULUM[level])
        env = _wrap_eval_env(
            MazeEnv(config=cfg),
            frame_stack=frame_stack,
            action_mask=action_mask,
            enemy_aware_shoot=enemy_aware_shoot,
        )
        level_eps = []
        try:
            for i in range(n_maps):
                map_seed = int(seed_base + level * 1000 + i)
                options = None
                if map_generator is not None:
                    md = map_generator(cfg, map_seed)
                    options = {"map_data": md}
                ep = rollout_episode(
                    model,
                    env,
                    options=options,
                    seed=map_seed,
                    rng=rng,
                    deterministic=deterministic,
                    action_mask=action_mask,
                    enemy_aware_shoot=enemy_aware_shoot,
                    recurrent=recurrent,
                    d4_tta=d4_tta,
                )
                ep["level"] = level
                ep["map_seed"] = map_seed
                ep["solution_length"] = None
                ep["spl"] = None
                ep["step_ratio"] = None
                level_eps.append(ep)
                all_episodes.append(ep)
        finally:
            env.close()
        per_level[str(level)] = {
            **aggregate_episodes(level_eps),
            "level": level,
            "name": cfg.get("name", f"L{level}"),
        }
    return {
        "source": source_name,
        "n_maps_per_level": n_maps,
        "seed_base": seed_base,
        "overall": aggregate_episodes(all_episodes),
        "per_level": per_level,
        "episodes": all_episodes,
    }


def group_seed_results(reports):
    """Aggregate benchmark results across seeds sharing the same method group."""
    groups = defaultdict(list)
    for row in reports:
        group = row.get("group") or row["label"]
        groups[group].append(row)
    summary = {}
    for group, items in sorted(groups.items()):
        entry = {"n_runs": len(items), "labels": [it["label"] for it in items]}
        for suite in ("dataset_eval", "procedural_eval", "ood_eval"):
            present = [it[suite] for it in items if suite in it and it[suite] is not None]
            if not present:
                continue
            win_rates = [p["overall"]["win_rate"] for p in present]
            returns = [p["overall"]["mean_return_raw"] for p in present]
            spls = [p["overall"]["mean_spl"] for p in present if p["overall"].get("mean_spl") is not None]
            per_level = {}
            all_lvls = sorted({lvl for p in present for lvl in p["per_level"]}, key=int)
            for lvl in all_lvls:
                lw = [p["per_level"][lvl]["win_rate"] for p in present if lvl in p["per_level"]]
                lr = [p["per_level"][lvl]["mean_return_raw"] for p in present if lvl in p["per_level"]]
                per_level[lvl] = {
                    "win_rate_mean": float(np.mean(lw)),
                    "win_rate_std": float(np.std(lw)),
                    "return_mean": float(np.mean(lr)),
                    "return_std": float(np.std(lr)),
                }
            entry[suite] = {
                "win_rate_mean": float(np.mean(win_rates)),
                "win_rate_std": float(np.std(win_rates)),
                "return_mean": float(np.mean(returns)),
                "return_std": float(np.std(returns)),
                "spl_mean": float(np.mean(spls)) if spls else None,
                "spl_std": float(np.std(spls)) if spls else None,
                "per_level": per_level,
            }
        summary[group] = entry
    return summary


def _benchmark_one_worker(task):
    """Run all requested benchmark suites for one model in an isolated worker process."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    spec, label_override, group_override, dataset, split, procedural_maps, ood_ca_maps, seed_base, out_dir, d4_tta = task
    meta = resolve_checkpoint(spec)
    if label_override is not None:
        meta["label"] = label_override
    meta["group"] = group_override if group_override is not None else meta["label"]
    meta["d4_tta"] = bool(d4_tta)
    model = None if meta["path"] is None else load_model(meta["model_type"], meta["path"])
    eval_kw = dict(
        frame_stack=meta.get("frame_stack", 1),
        action_mask=meta.get("action_mask", False),
        enemy_aware_shoot=meta.get("enemy_aware_shoot", False),
        recurrent=meta.get("recurrent", False),
        d4_tta=bool(d4_tta),
    )
    ds_eval = benchmark_dataset(model, dataset=dataset, split=split, **eval_kw)
    proc_eval = (
        benchmark_procedural(model, n_maps=procedural_maps, seed_base=seed_base, **eval_kw)
        if procedural_maps > 0
        else None
    )
    ood_eval = (
        benchmark_procedural(
            model,
            n_maps=ood_ca_maps,
            seed_base=seed_base + 50000,
            map_generator=generate_ca_map,
            source_name="ood_cellular_automata",
            **eval_kw,
        )
        if ood_ca_maps > 0
        else None
    )
    report = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in meta.items()},
        "dataset_eval": ds_eval,
        "procedural_eval": proc_eval,
        "ood_eval": ood_eval,
    }
    out_file = Path(out_dir) / f"{meta['label']}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark trained models on test split and unseen maps")
    ap.add_argument("--dataset", default="maze_v1")
    ap.add_argument("--split", default="test", choices=("train", "validation", "test"))
    ap.add_argument("--models", nargs="+", required=True, help="'random', checkpoint .zip, or run dirs")
    ap.add_argument("--labels", nargs="*", help="Optional display labels matching --models")
    ap.add_argument("--groups", nargs="*", help="Optional group names for multi-seed aggregation")
    ap.add_argument("--procedural-maps", type=int, default=30, help="Unseen BSP maps per level (0 to skip)")
    ap.add_argument("--ood-ca-maps", type=int, default=0, help="Unseen Cellular Automata OOD maps per level (0 to skip)")
    ap.add_argument("--seed-base", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=1, help="Parallel worker processes across models")
    ap.add_argument("--d4-tta", action="store_true", help="Enable 8-fold D4 equivariant test-time augmentation")
    ap.add_argument("--output-dir", type=Path, default=EVALS_DIR / "benchmark")
    args = ap.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for idx, spec in enumerate(args.models):
        lbl = args.labels[idx] if args.labels and idx < len(args.labels) else None
        grp = args.groups[idx] if args.groups and idx < len(args.groups) else None
        tasks.append((
            spec, lbl, grp, args.dataset, args.split,
            args.procedural_maps, args.ood_ca_maps, args.seed_base, str(args.output_dir), args.d4_tta,
        ))

    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            reports = list(pool.map(_benchmark_one_worker, tasks))
    else:
        reports = [_benchmark_one_worker(t) for t in tasks]

    for rep in reports:
        ov = rep["dataset_eval"]["overall"]
        spl_str = f"{ov['mean_spl']:.3f}" if ov["mean_spl"] is not None else "N/A"
        line = (
            f"  {rep['label']:<28} | test={ov['win_rate']:5.1%} SPL={spl_str} "
            f"ret={ov['mean_return_raw']:+6.2f}"
        )
        if rep.get("procedural_eval"):
            pov = rep["procedural_eval"]["overall"]
            line += f" | bsp={pov['win_rate']:5.1%}"
        if rep.get("ood_eval"):
            oov = rep["ood_eval"]["overall"]
            line += f" | ood_ca={oov['win_rate']:5.1%}"
        print(line)

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "procedural_maps_per_level": args.procedural_maps,
        "ood_ca_maps_per_level": args.ood_ca_maps,
        "groups": group_seed_results(reports),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark summary to {summary_path}")
    return summary


if __name__ == "__main__":
    main()

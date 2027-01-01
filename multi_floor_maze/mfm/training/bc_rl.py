"""Imitation-Bootstrapped RL (Go-Explore / NetHack BC-to-PPO) strictly on train-split demos.

Pre-trains a policy with Behavioral Cloning ONLY on ``dataset``'s ``train`` split
witness solutions (optionally with 8-fold D4 symmetry augmentation), evaluates the
BC-only checkpoint on unseen validation maps, and then fine-tunes with MaskablePPO
or PPO + Rehearsal/PLR so the agent generalizes beyond static solver trajectories.

Zero validation or test scenarios are ever read during BC or RL training.
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from mfm.config.training import CURRICULUM_PLAN, PPO_ROLLOUT_STEPS
from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.env.wrappers import D4_SYMMETRIES, D4SymmetryWrapper, FrameStackDictWrapper, compute_action_mask
from mfm.evaluation.benchmark import benchmark_dataset
from mfm.paths import OUTPUTS
from mfm.training.research_lab import (
    LabCallback,
    LabSamplingEnv,
    PLRSampler,
    RehearsalFrontierSampler,
    build_lab_model,
)
from mfm.training.trainer import publish_checkpoint, publish_file, write_report


def collect_train_demos(dataset, *, frame_stack=1, d4_aug=True, max_per_level=None):
    """Replay ONLY train-split solutions to gather (obs, action, mask) pairs."""
    ds = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
    ids = ds.ids(split="train")
    if max_per_level is not None:
        by_lvl = {}
        for sid in ids:
            by_lvl.setdefault(sid.split("_", 1)[0], []).append(sid)
        ids = [sid for lvl in sorted(by_lvl) for sid in by_lvl[lvl][:max_per_level]]

    vis_list, vec_list, act_list, mask_list = [], [], [], []
    syms = list(range(8)) if d4_aug else [0]
    for sid in ids:
        sc = ds.load(sid)
        for sym in syms:
            _, _, env_to_aug, _ = D4_SYMMETRIES[sym]
            env = MazeEnv(dataset=ds, scenario_id=sid)
            if sym != 0:
                env = D4SymmetryWrapper(env, fixed_sym=sym)
            if frame_stack > 1:
                env = FrameStackDictWrapper(env, n_stack=frame_stack)
            obs, _ = env.reset()
            for a_env in sc.solution:
                a_aug = env_to_aug[a_env]
                mask = env.action_masks() if hasattr(env, "action_masks") else compute_action_mask(env)
                vis_list.append(obs["visual"].astype(np.float32))
                vec_list.append(obs["vector"].astype(np.float32))
                act_list.append(a_aug)
                mask_list.append(mask.astype(bool))
                obs, _, term, trunc, _ = env.step(a_aug)
                if term or trunc:
                    break
            env.close()

    return (
        np.stack(vis_list, axis=0),
        np.stack(vec_list, axis=0),
        np.asarray(act_list, dtype=np.int64),
        np.stack(mask_list, axis=0),
    )


def pretrain_bc(model, demos, *, epochs=15, batch_size=256, lr=1e-3, action_mask=True, seed=0):
    """Run masked/unmasked cross-entropy Behavioral Cloning on the SB3 actor."""
    vis_arr, vec_arr, act_arr, mask_arr = demos
    n = len(act_arr)
    rng = np.random.RandomState(seed)
    device = model.device
    policy = model.policy
    policy.set_training_mode(True)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    history = []
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        tot_loss, correct = 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            obs_t = {
                "visual": torch.from_numpy(vis_arr[idx]).to(device),
                "vector": torch.from_numpy(vec_arr[idx]).to(device),
            }
            acts_t = torch.from_numpy(act_arr[idx]).to(device)
            if action_mask:
                masks_t = torch.from_numpy(mask_arr[idx]).to(device)
                dist = policy.get_distribution(obs_t, action_masks=masks_t)
            else:
                dist = policy.get_distribution(obs_t)
            logits = dist.distribution.logits
            loss = -dist.log_prob(acts_t).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item()) * len(idx)
            correct += int((logits.argmax(dim=-1) == acts_t).sum().item())
        sched.step()
        history.append({"epoch": ep, "loss": tot_loss / n, "acc": correct / n})
    policy.set_training_mode(False)
    return history


def train_bc_rl(
    prefix: str,
    *,
    algorithm: str = "maskable_ppo",
    curriculum: str = "rehearsal",
    extractor: str = "drc_plan",
    dataset: str = "maze_v1",
    seed: int = 0,
    device: str = "cuda",
    bc_epochs: int = 20,
    rl_timesteps: int = 2_000_000,
    eval_every: int = 335_000,
    n_envs: int = 8,
    frame_stack: int = 1,
    d4_aug: bool = True,
    decouple_ac: bool = True,
    bebold: bool = False,
    ent_coef: float = 0.015,
    lr: float = 1.5e-4,
    max_train_per_level: int | None = None,
):
    action_mask = algorithm == "maskable_ppo"
    ds = Dataset(dataset)
    block = n_envs * PPO_ROLLOUT_STEPS
    aligned_eval = max(block, math.ceil(eval_every / block) * block)
    aligned_total = max(block, math.ceil(rl_timesteps / block) * block) if rl_timesteps > 0 else 0

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=OUTPUTS, prefix=f"{prefix}_run_"))
    print(
        f"Training BC+RL {prefix} | algo={algorithm} ext={extractor} fs={frame_stack} "
        f"d4={d4_aug} decouple={decouple_ac} bc_epochs={bc_epochs} rl_steps={aligned_total:,} -> {directory}"
    )

    if curriculum == "plr":
        sampler = PLRSampler(ds, seed=seed, max_per_level=max_train_per_level)
    else:
        sampler = RehearsalFrontierSampler(ds, seed=seed, replay_prob=0.45, max_per_level=max_train_per_level)
        # Start with full L1..L9 rehearsal right away since BC already saw L1..L9 train maps!
        sampler.frontier = 9

    def make_sub(idx):
        def _init():
            env = LabSamplingEnv(
                ds,
                sampler,
                frame_stack=frame_stack,
                action_mask=action_mask,
                bebold=bebold,
                d4_aug=d4_aug,
                aug_seed=seed + idx * 97,
            )
            env.reset(seed=seed + idx * 1000)
            return env
        return _init

    base = DummyVecEnv([make_sub(i) for i in range(n_envs)])
    vec = VecNormalize(base, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
    model = build_lab_model(
        vec,
        algorithm=algorithm,
        extractor=extractor,
        features_dim=128,
        gamma=0.99,
        ent_coef=ent_coef,
        learning_rate=lr,
        lr_decay=True,
        n_steps=PPO_ROLLOUT_STEPS,
        batch_size=256,
        n_epochs=4,
        device=device,
        seed=seed,
        decouple_ac=decouple_ac,
    )

    demos = collect_train_demos(ds, frame_stack=frame_stack, d4_aug=d4_aug, max_per_level=max_train_per_level)
    print(f"  Collected {len(demos[2]):,} train-only demo steps (d4={d4_aug})")
    bc_hist = pretrain_bc(model, demos, epochs=bc_epochs, action_mask=action_mask, seed=seed)
    print(f"  BC epoch {bc_hist[-1]['epoch']}: loss={bc_hist[-1]['loss']:.4f} acc={bc_hist[-1]['acc']:.1%}")

    # Evaluate BC-only policy on validation split & save bc_only checkpoint
    bc_val = benchmark_dataset(
        model, dataset=ds, split="validation", frame_stack=frame_stack, action_mask=action_mask
    )
    bov = bc_val["overall"]
    bc_lvls = {str(k): v["win_rate"] for k, v in bc_val["per_level"].items()}
    print(
        f"  [BC-only] val_win={bov['win_rate']:.1%} SPL={bov['mean_spl']:.3f} ret={bov['mean_return_raw']:+.2f} | "
        + " ".join(f"L{k}:{v:.0%}" for k, v in sorted(bc_lvls.items(), key=lambda x: int(x[0])))
    )
    bc_ckpt = directory / "eval_0_bc"
    bc_ckpt.mkdir()
    model.save(bc_ckpt / "model.zip")
    vec.save(bc_ckpt / "vecnormalize.pkl")

    report = {
        "config": {
            "algorithm": algorithm,
            "curriculum": curriculum,
            "extractor": extractor,
            "dataset": str(dataset),
            "seed": seed,
            "bc_epochs": bc_epochs,
            "rl_timesteps": aligned_total,
            "d4_aug": d4_aug,
            "decouple_ac": decouple_ac,
            "ent_coef": ent_coef,
        },
        "imitation_warmstart": True,
        "demo_steps": int(len(demos[2])),
        "bc_history": bc_hist,
        "frame_stack": frame_stack,
        "action_mask": action_mask,
        "recurrent": False,
        "status": "running",
        "evaluations": [
            {
                "checkpoint": bc_ckpt.name,
                "timesteps": 0,
                "mean_win_rate": bov["win_rate"],
                "mean_spl": bov["mean_spl"],
                "mean_return_raw": bov["mean_return_raw"],
                "level_win_rates": bc_lvls,
            }
        ],
    }
    write_report(directory, report)

    best_score = (bov["win_rate"], bov["mean_spl"] or 0.0, bov["mean_return_raw"])
    best_ckpt = bc_ckpt
    last_ckpt = bc_ckpt

    try:
        if aligned_total > 0:
            # Update rehearsal weights using BC validation accuracy so RL immediately focuses on weak levels!
            if isinstance(sampler, RehearsalFrontierSampler):
                sampler.update_validation({int(k): v for k, v in bc_lvls.items()}, progress_fraction=1.0)
            with (directory / "episodes.jsonl").open("w", encoding="utf-8") as stream:
                callback = LabCallback(sampler=sampler, gamma=0.99, stream=stream)
                remaining = aligned_total
                eval_idx = 0
                while remaining > 0:
                    chunk = min(aligned_eval, remaining)
                    model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
                    remaining -= chunk
                    eval_idx += 1
                    val_eval = benchmark_dataset(
                        model, dataset=ds, split="validation", frame_stack=frame_stack, action_mask=action_mask
                    )
                    ov = val_eval["overall"]
                    lvl_wrs = {int(k): v["win_rate"] for k, v in val_eval["per_level"].items()}
                    if isinstance(sampler, RehearsalFrontierSampler):
                        sampler.update_validation(lvl_wrs, progress_fraction=1.0)
                    score = (ov["win_rate"], ov["mean_spl"] or 0.0, ov["mean_return_raw"])
                    ckpt = directory / f"eval_{eval_idx}"
                    ckpt.mkdir()
                    model.save(ckpt / "model.zip")
                    vec.save(ckpt / "vecnormalize.pkl")
                    last_ckpt = ckpt
                    if score >= best_score:
                        best_score = score
                        best_ckpt = ckpt
                    report["evaluations"].append(
                        {
                            "checkpoint": ckpt.name,
                            "timesteps": int(model.num_timesteps),
                            "mean_win_rate": ov["win_rate"],
                            "mean_spl": ov["mean_spl"],
                            "mean_return_raw": ov["mean_return_raw"],
                            "level_win_rates": {str(k): v for k, v in sorted(lvl_wrs.items())},
                        }
                    )
                    write_report(directory, report)
                    lvl_str = " ".join(f"L{k}:{v:.0%}" for k, v in sorted(lvl_wrs.items()))
                    print(
                        f"  step={model.num_timesteps:>8,d} | val_win={ov['win_rate']:.1%} "
                        f"SPL={ov['mean_spl']:.3f} ret={ov['mean_return_raw']:+.2f} | {lvl_str}"
                    )
    finally:
        vec.close()

    publish_checkpoint(best_ckpt, directory / "best.zip")
    publish_checkpoint(last_ckpt, directory / "last.zip")
    publish_checkpoint(best_ckpt, directory / "final.zip")
    publish_file(directory / "final.zip", OUTPUTS / f"{prefix}_final.zip")
    report["best"] = best_ckpt.name
    report["last"] = last_ckpt.name
    report["best_val_win_rate"] = best_score[0]
    report["status"] = "completed"
    write_report(directory, report)
    print(f"Completed BC+RL {prefix}. Best={best_ckpt.name} val_win={best_score[0]:.1%} SPL={best_score[1]:.3f}")
    return directory / "final.zip"


def main(argv=None):
    ap = argparse.ArgumentParser(description="BC (train-split only) + RL fine-tuning")
    ap.add_argument("--name", default="m10b_bc_rl")
    ap.add_argument("--algo", choices=("ppo", "maskable_ppo"), default="maskable_ppo")
    ap.add_argument("--curriculum", choices=("rehearsal", "plr"), default="rehearsal")
    ap.add_argument(
        "--extractor",
        choices=("global", "coord_spatial", "relational", "simba_coord", "drc_plan"),
        default="drc_plan",
    )
    ap.add_argument("--dataset", default="maze_v1")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bc-epochs", type=int, default=20)
    ap.add_argument("--rl-timesteps", type=int, default=2_000_000)
    ap.add_argument("--eval-every", type=int, default=335_000)
    ap.add_argument("--frame-stack", type=int, default=1)
    ap.add_argument("--no-d4-aug", action="store_true")
    ap.add_argument("--no-decouple-ac", action="store_true")
    ap.add_argument("--bebold", action="store_true")
    ap.add_argument("--ent-coef", type=float, default=0.015)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--max-train-per-level", type=int, default=None)
    args = ap.parse_args(argv)

    for seed in args.seed:
        prefix = f"{args.name}_{Path(args.dataset).name}_s{seed}"
        train_bc_rl(
            prefix,
            algorithm=args.algo,
            curriculum=args.curriculum,
            extractor=args.extractor,
            dataset=args.dataset,
            seed=seed,
            device=args.device,
            bc_epochs=args.bc_epochs,
            rl_timesteps=args.rl_timesteps,
            eval_every=args.eval_every,
            frame_stack=args.frame_stack,
            d4_aug=not args.no_d4_aug,
            decouple_ac=not args.no_decouple_ac,
            bebold=args.bebold,
            ent_coef=args.ent_coef,
            lr=args.lr,
            max_train_per_level=args.max_train_per_level,
        )


if __name__ == "__main__":
    main()

"""Fit an observation-only action-risk head from train-only simulator branches."""

import argparse
import copy
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.env.observation import N_CHANNELS, N_VEC
from mfm.env.wrappers import (
    D4_SYMMETRIES,
    FrameStackDictWrapper,
    compute_action_mask,
    transform_batch_d4_torch,
)
from mfm.models.action_risk import ACTION_COUNT, ActionRiskHead, has_visible_hazard
from mfm.paths import EVALS_DIR
from mfm.training.sota_rl import load_sota_spo_checkpoint


HARD_LEVELS = (7, 8, 9)
EXPLORATION_RATE = 0.10
FRAME_STACK = 4
FIT_EPOCHS = 10
FIT_BATCH_SIZE = 256
FIT_LEARNING_RATE = 1e-3


def counterfactual_hp_losses(env, legal_actions):
    """Test each legal action from the same live state on a separate copy."""
    base = env.unwrapped
    hp = base.agent.hp
    losses = np.zeros(ACTION_COUNT, dtype=bool)
    # A branch only steps once. It never samples a scenario or changes the
    # StaticMaze graph, which MazeEnv replaces when a key or door changes.
    shared = {id(base.source): base.source, id(base._maze): base._maze}
    for action in np.flatnonzero(legal_actions):
        branch = copy.deepcopy(base, shared.copy())
        _, _, _, _, info = branch.step(int(action))
        losses[action] = info["hp"] < hp
    return losses


def collect_level(task):
    checkpoint, dataset, level, seed = task
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    policy = load_sota_spo_checkpoint(checkpoint)
    channels = policy.net.pi_encoder._observation_space["visual"].shape[0]
    if policy.recurrent or channels != N_CHANNELS * FRAME_STACK:
        raise ValueError(f"Expected a feedforward four-frame SPO checkpoint: {checkpoint}")
    ds = Dataset(dataset)
    scenarios = ds.ids(split="train", level=level)
    env = FrameStackDictWrapper(MazeEnv(dataset=ds, split="train", level=level), FRAME_STACK)
    visuals, vectors, masks, targets = [], [], [], []
    steps = 0
    try:
        for scenario_id in scenarios:
            obs, _ = env.reset(options={"scenario_id": scenario_id})
            done = False
            while not done:
                legal = compute_action_mask(env, enemy_aware_shoot=True)
                if has_visible_hazard(obs):
                    visuals.append(obs["visual"].astype(np.uint8))
                    vectors.append(obs["vector"])
                    masks.append(legal)
                    targets.append(counterfactual_hp_losses(env, legal))

                if rng.random() < EXPLORATION_RATE:
                    action = int(rng.choice(np.flatnonzero(legal)))
                else:
                    action, _ = policy.predict(obs, action_masks=legal)
                obs, _, terminated, truncated, _ = env.step(action)
                steps += 1
                done = terminated or truncated
    finally:
        env.close()

    if not visuals:
        raise RuntimeError(f"No hazard snapshots collected for {checkpoint} L{level}")
    arrays = tuple(np.stack(items) for items in (visuals, vectors, masks, targets))
    report = {
        "checkpoint": str(checkpoint),
        "level": level,
        "rng_seed": seed,
        "maps": len(scenarios),
        "rollout_steps": steps,
        "snapshots": len(visuals),
        "counterfactual_steps": int(arrays[2].sum()),
        "hp_loss_labels": int(arrays[3].sum()),
        "rerank_gate_snapshots": int(np.count_nonzero(arrays[1][:, -N_VEC] <= 0)),
    }
    print(f"Collected L{level} from {checkpoint.parent.name}: {report['snapshots']:,} snapshots", flush=True)
    return arrays, report


def augment_risk_batch(visual, vector, masks, targets, symmetries):
    placeholders = torch.zeros_like(symmetries)
    vis_aug, vec_aug, _, masks_aug = transform_batch_d4_torch(
        visual, vector, placeholders, masks, symmetries
    )
    inverse_actions = torch.as_tensor([row[3] for row in D4_SYMMETRIES])
    targets_aug = targets.gather(1, inverse_actions[symmetries])
    return vis_aug, vec_aug, masks_aug, targets_aug


def fit_head(arrays, seed):
    rng = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    visual, vector, masks, targets = (torch.from_numpy(array) for array in arrays)
    head = ActionRiskHead(FRAME_STACK, visual.shape[-1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=FIT_LEARNING_RATE)
    losses = []
    for epoch in range(FIT_EPOCHS):
        epoch_sum = 0.0
        action_count = 0
        for indices in torch.randperm(len(visual), generator=rng).split(FIT_BATCH_SIZE):
            symmetries = torch.randint(8, (len(indices),), generator=rng)
            vis, vec, legal, y = augment_risk_batch(
                visual[indices].float(), vector[indices], masks[indices], targets[indices], symmetries
            )
            logits = head(vis, vec)[legal]
            loss = F.binary_cross_entropy_with_logits(logits, y[legal].float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_sum += float(loss.detach()) * logits.numel()
            action_count += logits.numel()
        losses.append(epoch_sum / action_count)
        print(f"Action risk epoch {epoch + 1}/{FIT_EPOCHS}: masked BCE {losses[-1]:.4f}", flush=True)
    return head, losses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset", default="maze_v1")
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--output-dir", type=Path, default=EVALS_DIR / "m18_action_risk")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    checkpoints = [path / "final.pt" if path.is_dir() else path for path in args.checkpoints]
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            parser.error(f"Checkpoint missing: {checkpoint}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (checkpoint, args.dataset, level, args.seed + index * 100 + level)
        for index, checkpoint in enumerate(checkpoints)
        for level in HARD_LEVELS
    ]
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(tasks)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        collection = list(pool.map(collect_level, tasks))

    arrays = tuple(np.concatenate(column) for column in zip(*(item[0] for item in collection)))
    collectors = [item[1] for item in collection]
    del collection
    print(f"Fitting action risk on {len(arrays[0]):,} train snapshots", flush=True)
    torch.set_num_threads(4)
    head, losses = fit_head(arrays, args.seed)
    report = {
        "dataset": args.dataset,
        "split": "train",
        "levels": list(HARD_LEVELS),
        "seed": args.seed,
        "exploration_rate": EXPLORATION_RATE,
        "label": "next_hp < current_hp",
        "augmentation": "random D4 transform per snapshot and epoch",
        "fit": {
            "epochs": FIT_EPOCHS,
            "batch_size": FIT_BATCH_SIZE,
            "learning_rate": FIT_LEARNING_RATE,
            "masked_bce": losses,
        },
        "collectors": collectors,
        "total": {
            key: sum(row[key] for row in collectors)
            for key in (
                "maps", "rollout_steps", "snapshots", "counterfactual_steps", "hp_loss_labels",
                "rerank_gate_snapshots",
            )
        },
    }
    report_path = args.output_dir / "train_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    payload = {"frame_stack": head.frame_stack, "side": head.side, "state_dict": head.state_dict()}
    pending = args.output_dir / "head.tmp"
    pending_path = args.output_dir / "head.pt"
    torch.save(payload, pending)
    pending.replace(pending_path)
    print(f"Saved {pending_path} and {report_path}", flush=True)


if __name__ == "__main__":
    main()

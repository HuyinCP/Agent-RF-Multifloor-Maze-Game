"""
Đánh giá tất cả thí nghiệm (exp1..exp5 + random) trên 100 map/level.
Lưu JSON đầy đủ: expected return, returns[], terminations (win/timeout/death), steps — để vẽ biểu đồ trong Zeppelin.

Usage:
  python -m mfm.evaluation.experiments                    # eval tất cả
  python -m mfm.evaluation.experiments --only exp1_ppo   # chỉ exp1
  python -m mfm.evaluation.experiments --n-maps 50       # nhanh hơn
"""

import argparse
import json

import numpy as np

from mfm.config.experiments import EXPERIMENTS
from mfm.evaluation.evaluator import evaluate_one_level
from mfm.models.checkpoints import load_experiment
from mfm.paths import EVALS_DIR

N_MAPS = 100
SEED_BASE = 20000


def evaluate_experiment(exp_id, n_maps, seed_base):
    if exp_id == "random":
        model = None
        label = "Random"
    else:
        model = load_experiment(exp_id)
        if model is None:
            print(f"  Skip {exp_id}: no model file")
            return None
        label = exp_id
    levels = list(range(1, 10))
    results = []
    for level in levels:
        row = evaluate_one_level(model, level, n_maps, seed_base, label=label)
        results.append(row)
        print(
            f"  L{level} {row['name']}: reward={row['mean_reward']:+.2f} ± {row['std_reward']:.2f} | "
            f"win={row['success_rate']:.1%} | term win/timeout/death = {row['terminations']['win']}/{row['terminations']['timeout']}/{row['terminations']['death']}"
        )
    overall_win = np.mean([r["success_rate"] for r in results])
    overall_rew = np.mean([r["mean_reward"] for r in results])
    return {
        "experiment_id": exp_id,
        "label": label,
        "n_maps_per_level": n_maps,
        "seed_base": seed_base,
        "results": results,
        "overall_mean_reward": float(overall_rew),
        "overall_success_rate": float(overall_win),
    }


def main():
    ap = argparse.ArgumentParser(
        description="Đánh giá tất cả thí nghiệm (exp1..exp5 + random)"
    )
    ap.add_argument(
        "--only",
        type=str,
        default=None,
        help="Chỉ eval 1 (exp1_ppo, exp2_a2c, ..., random)",
    )
    ap.add_argument("--n-maps", type=int, default=N_MAPS, help="Số map mỗi level")
    ap.add_argument("--seed-base", type=int, default=SEED_BASE, help="Seed base")
    args = ap.parse_args()

    EVALS_DIR.mkdir(parents=True, exist_ok=True)
    experiment_ids = [*EXPERIMENTS, "random"]
    if args.only:
        experiment_ids = [args.only]

    for exp_id in experiment_ids:
        print("\n" + "=" * 60)
        print(f"Eval: {exp_id}")
        print("=" * 60)
        data = evaluate_experiment(exp_id, args.n_maps, args.seed_base)
        if data is None:
            continue
        out_path = EVALS_DIR / f"{exp_id}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Lưu: {out_path}")
        print(
            f"  Overall: mean_reward={data['overall_mean_reward']:+.2f} | win_rate={data['overall_success_rate']:.1%}"
        )

    print("\n" + "=" * 60)
    print("ĐÁNH GIÁ HOÀN TẤT")
    print("=" * 60)


if __name__ == "__main__":
    main()

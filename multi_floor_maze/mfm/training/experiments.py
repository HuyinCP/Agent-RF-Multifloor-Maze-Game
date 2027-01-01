"""Train all experiments or select an ID with --only."""

import argparse

from mfm.config.experiments import EXPERIMENTS


def main():
    ap = argparse.ArgumentParser(description="Train nhiều thí nghiệm PPO/A2C")
    ap.add_argument(
        "--only",
        type=str,
        default=None,
        choices=list(EXPERIMENTS),
        help="Chỉ chạy 1 thí nghiệm (exp1_ppo, exp2_a2c, ...)",
    )
    from mfm.training.trainer import add_run_options, train_from_options

    add_run_options(ap)
    args = ap.parse_args()

    to_run = [args.only] if args.only else list(EXPERIMENTS)
    for exp_id in to_run:
        spec = EXPERIMENTS[exp_id]
        print(spec["name"])
        train_from_options(exp_id, spec["run"], args)
    print("\n" + "=" * 60)
    print("TẤT CẢ THÍ NGHIỆM HOÀN TẤT")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""Smoke tests for minimalist figures4papers-style plotting utilities."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mfm.evaluation.plots import (
    PALETTE,
    plot_data_scaling,
    plot_horizontal_ablation,
    plot_learning_curves,
    plot_learning_curves_two_panel,
    plot_level_heatmap,
    plot_multiaxis_radar,
    plot_overall_bars,
    plot_paired_before_after,
)


class PlotsTests(unittest.TestCase):
    def test_generate_all_four_figure_types(self):
        summary = {
            "groups": {
                "random": {
                    "dataset_eval": {
                        "win_rate_mean": 0.056,
                        "win_rate_std": 0.0,
                        "spl_mean": 0.009,
                        "spl_std": 0.0,
                        "per_level": {str(i): {"win_rate_mean": 0.2 if i == 1 else 0.0} for i in range(1, 10)},
                    },
                    "procedural_eval": {"win_rate_mean": 0.056, "win_rate_std": 0.0},
                    "ood_eval": {
                        "win_rate_mean": 0.141,
                        "win_rate_std": 0.0,
                        "per_level": {str(i): {"win_rate_mean": 0.3 if i == 1 else 0.0} for i in range(1, 10)},
                    },
                },
                "proposed": {
                    "dataset_eval": {
                        "win_rate_mean": 0.985,
                        "win_rate_std": 0.014,
                        "spl_mean": 0.920,
                        "spl_std": 0.013,
                        "per_level": {str(i): {"win_rate_mean": 1.0 if i != 4 else 0.93} for i in range(1, 10)},
                    },
                    "procedural_eval": {"win_rate_mean": 0.987, "win_rate_std": 0.006},
                    "ood_eval": {
                        "win_rate_mean": 0.985,
                        "win_rate_std": 0.005,
                        "per_level": {str(i): {"win_rate_mean": 0.98} for i in range(1, 10)},
                    },
                },
            }
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run_0"
            run_dir.mkdir()
            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "evaluations": [
                            {"timesteps": 335000, "mean_win_rate": 0.45},
                            {"timesteps": 670000, "mean_win_rate": 0.72},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            p1 = root / "bars.png"
            p2 = root / "heat.png"
            p3 = root / "curves.png"
            p4 = root / "scale.png"

            p5 = root / "ablation.png"
            p6 = root / "radar.png"
            p7 = root / "tta.png"
            p8 = root / "curves_two_panel.png"

            plot_overall_bars(summary, p1)
            plot_level_heatmap(summary, "dataset_eval", p2, show_mean_col=True, separator_after_row=0)
            plot_learning_curves([("Proposed", [run_dir], PALETTE["blue_main"], "-")], p3)
            plot_data_scaling(
                [("Proposed", [20, 40, 80], [0.93, 0.98, 0.99], [0.98, 0.97, 0.99], PALETTE["blue_main"], "o")],
                p4,
            )
            plot_horizontal_ablation(summary, p5, [("random", "Random"), ("proposed", "Proposed")])
            plot_multiaxis_radar(
                ["Test", "BSP", "OOD", "SPL", "L7-9", "OOD L7-9"],
                [{"label": "Proposed", "values": [98, 99, 98, 92, 95, 97], "color": PALETTE["blue_main"]}],
                p6,
            )
            plot_paired_before_after(summary, [("Model", "random", "proposed")], p7)
            plot_learning_curves_two_panel(
                [
                    {"title": "(a)", "series": [("Proposed", [run_dir], PALETTE["blue_main"], "-")]},
                    {"title": "(b)", "series": [("Proposed", [run_dir], PALETTE["blue_main"], "-")]},
                ],
                p8,
            )
            for p in (p1, p2, p3, p4, p5, p6, p7, p8):
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()

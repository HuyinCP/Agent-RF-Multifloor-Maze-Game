"""Reproducible paper-figure generator reading directly from benchmark & run_summaries JSONs.

Usage:
    python -m mfm.evaluation.generate_paper_charts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from mfm.evaluation.plots import (
    PALETTE,
    plot_data_scaling,
    plot_horizontal_ablation,
    plot_learning_curves_two_panel,
    plot_level_heatmap,
    plot_multiaxis_radar,
    plot_overall_bars,
    plot_paired_before_after,
)
from mfm.paths import EVALS_DIR, FIGURES_DIR, OUTPUTS


def _default_paths() -> tuple[Path, Path, Path]:
    return (
        EVALS_DIR / "final_unified_benchmark",
        OUTPUTS / "run_summaries",
        FIGURES_DIR / "charts",
    )


def _hard_levels_win_rate(group: dict, suite: str = "dataset_eval") -> float:
    pl = group.get(suite, {}).get("per_level", {})
    vals = [pl.get(str(lvl), {}).get("win_rate_mean", 0.0) for lvl in (7, 8, 9)]
    return float(np.mean(vals)) * 100.0


def _find_runs(run_summaries_dir: Path, prefix: str) -> list[Path]:
    return sorted(p for p in run_summaries_dir.glob(f"{prefix}*") if p.is_dir())


def generate_all_charts(
    benchmark_dir: Path,
    run_summaries_dir: Path,
    out_dir: Path,
) -> list[Path]:
    summary_path = benchmark_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    groups = summary["groups"]
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []

    # ------------------------------------------------------------------
    # Fig 1: Overall 4-metric comparison + dedicated right legend panel
    # ------------------------------------------------------------------
    fig1_specs = [
        ("random", "Random", PALETTE["neutral"]),
        ("seq_ppo", "Seq PPO (Baseline)", PALETTE["red_1"]),
        ("alp_gmm_ppo", "ALP-GMM PPO (Baseline)", PALETTE["red_2"]),
        ("mixed_ppo", "Mixed PPO (Baseline)", PALETTE["red_strong"]),
        ("m1_coord_rehearsal", "M1: CoordSpatial", PALETTE["green_1"]),
        ("m3_maskable_coord_rehearsal", "M3: Maskable + Coord", PALETTE["green_2"]),
        ("m9_drc_d4_decoupled", "M9: DRC Planning + D4", PALETTE["green_3"]),
        ("m10a_pure_drc", "M10a: ZPD + SIL (Pure RL)", PALETTE["blue_pale"]),
        ("m13_pure_exitsil_drc_tta", "M13: ExIt-SIL + TTA (Pure RL)", PALETTE["blue_light"]),
        ("m16_sota_pqn_btr", "M16: PQN-BTR (Off-Policy RL)", PALETTE["teal"]),
        ("m17_sota_drc_gru", "M17: DRC-GRU + SPO (Pure RL)", PALETTE["blue_mid"]),
        ("m15_sota_simbav2", "M15: SimBaV2 + SPO (Pure RL)", PALETTE["blue_secondary"]),
        ("m14_sota_spo_drc_tta", "M14: SPO + HL-Gauss + TTA (Pure RL)", PALETTE["blue_main"]),
        (
            "m10b_bc_rl",
            "M10b: BC + RL (Imitation + RL)",
            PALETTE["amber_fill"],
            "///",
            PALETTE["amber_edge"],
        ),
    ]
    fig1_path = out_dir / "fig1_overall_comparison.png"
    plot_overall_bars(
        summary,
        fig1_path,
        method_specs=fig1_specs,
        separator_before=13,
        bold_index=12,
    )
    outputs.append(fig1_path)

    # ------------------------------------------------------------------
    # Fig 2: 100% Pure RL horizontal alpha-gradient ablation (ImmunoStruct)
    # ------------------------------------------------------------------
    fig2_steps = [
        ("seq_ppo", "Baseline CNN (Seq PPO)"),
        ("m1_coord_rehearsal", "+ Spatial Coord (M1)"),
        ("m3_maskable_coord_rehearsal", "+ Action Masking (M3)"),
        ("m9_drc_d4_decoupled", "+ DRC Planning & D4 (M9)"),
        ("m10a_pure_drc", "+ ZPD / SIL / FS4 (M10a)"),
        ("m13_pure_exitsil_drc", "+ ExIt-SIL (M13)"),
        ("m13_pure_exitsil_drc_tta", "+ D4-TTA (M13+TTA)"),
        ("m16_sota_pqn_btr", "M16: PQN-BTR (Off-Policy)"),
        ("m17_sota_drc_gru", "M17: DRC-GRU + SPO + HL-Gauss"),
        ("m15_sota_simbav2", "M15: SimBaV2 + SPO + HL-Gauss"),
        ("m14_sota_spo_drc", "M14: DRC + SPO + HL-Gauss"),
        ("m14_sota_spo_drc_tta", "M14 + D4-TTA (Pure RL SOTA)"),
    ]
    fig2_path = out_dir / "fig2_pure_rl_ablation.png"
    plot_horizontal_ablation(
        summary,
        fig2_path,
        fig2_steps,
        separator_before=7,
        bold_top=True,
    )
    outputs.append(fig2_path)

    # ------------------------------------------------------------------
    # Fig 3: Two-panel minimalist validation curves (MACL / VIGIL style)
    # ------------------------------------------------------------------
    m13_bridge_color = "#6C9BD2"
    panel_a_series = [
        (
            "M13: ExIt-SIL + DRC",
            _find_runs(run_summaries_dir, "m13_pure_exitsil_drc_maze_v1_"),
            m13_bridge_color,
            "-",
            {"marker": "v", "linewidth": 2.5, "markersize": 5.8, "zorder": 5, "min_evals": 9},
        ),
        (
            "M10a: ZPD + SIL + DRC",
            _find_runs(run_summaries_dir, "m10a_pure_zpd_sil_drc_fs4_maze_v1_"),
            PALETTE["blue_soft"],
            "-",
            {"marker": "D", "linewidth": 2.2, "markersize": 5.2, "zorder": 4, "min_evals": 9},
        ),
        (
            "M3: Maskable + CoordSpatial",
            _find_runs(run_summaries_dir, "m3_maskable_coord_rehearsal_maze_v1_"),
            PALETTE["green_deep"],
            "-",
            {"marker": "^", "linewidth": 2.2, "markersize": 5.5, "zorder": 4, "min_evals": 9},
        ),
        (
            "M1: CoordSpatial + Rehearsal",
            _find_runs(run_summaries_dir, "idea1_coord_rehearsal_maze_v1_"),
            PALETTE["green_2"],
            "-",
            {"marker": "s", "linewidth": 2.0, "markersize": 4.8, "zorder": 3, "min_evals": 9},
        ),
        (
            "Mixed PPO (Baseline CNN)",
            _find_runs(run_summaries_dir, "mixed_ppo_maze_v1_"),
            PALETTE["red_strong"],
            "-",
            {"marker": "o", "linewidth": 2.2, "markersize": 5.2, "zorder": 3, "min_evals": 9},
        ),
    ]

    panel_b_series = [
        (
            "M10b: BC + RL (Imitation + RL)",
            _find_runs(run_summaries_dir, "m10b_bc_rl_fs4_drc_mask_maze_v1_"),
            PALETTE["amber_main"],
            "--",
            {"marker": "s", "linewidth": 2.5, "markersize": 5.6, "zorder": 6, "min_evals": 6},
        ),
        (
            "M14: SPO + HL-Gauss + DRC (Pure RL SOTA)",
            _find_runs(run_summaries_dir, "m14_sota_spo_hlgauss_drc_maze_v1_"),
            PALETTE["blue_main"],
            "-",
            {"marker": "o", "linewidth": 3.1, "markersize": 6.4, "zorder": 7, "min_evals": 10, "bold_label": True},
        ),
        (
            "M15: SimBaV2 + SPO + HL-Gauss",
            _find_runs(run_summaries_dir, "m15_sota_simbav2_spo_hlgauss_maze_v1_"),
            PALETTE["blue_secondary"],
            "-",
            {"marker": "^", "linewidth": 2.3, "markersize": 5.8, "zorder": 5, "min_evals": 10},
        ),
        (
            "M17: DRC-GRU + SPO + HL-Gauss",
            _find_runs(run_summaries_dir, "m17_sota_drc_gru_spo_hlgauss_maze_v1_"),
            "#5E718A",
            "-",
            {"marker": "P", "linewidth": 2.2, "markersize": 5.6, "zorder": 5, "min_evals": 10},
        ),
        (
            "M16: PQN-BTR (Off-Policy, mean + seeds)",
            _find_runs(run_summaries_dir, "m16_sota_pqn_btr_munchausen_maze_v1_"),
            PALETTE["teal_main"],
            "-",
            {"marker": "D", "linewidth": 2.3, "markersize": 5.4, "zorder": 5, "min_evals": 10, "show_seeds": True},
        ),
        (
            "M13: ExIt-SIL + DRC (Wave 7 Ref.)",
            _find_runs(run_summaries_dir, "m13_pure_exitsil_drc_maze_v1_"),
            m13_bridge_color,
            "-",
            {"marker": "v", "linewidth": 2.1, "markersize": 5.2, "zorder": 3, "min_evals": 9, "alpha": 0.90},
        ),
    ]

    fig3_path = out_dir / "fig3_learning_curves.png"
    plot_learning_curves_two_panel(
        [
            {
                "title": "(a) Waves 1–7: Spatial & Curriculum Progression",
                "series": panel_a_series,
                "max_millions": 3.40,
                "xlim": (-0.08, 3.55),
                "xticks": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
                "legend_ncols": 1,
                "legend_loc": "upper left",
                "legend_bbox": (0.02, -0.24),
            },
            {
                "title": "(b) Wave 8: Pure RL SOTA vs. Imitation + RL",
                "series": panel_b_series,
                "max_millions": 4.05,
                "xlim": (-0.08, 4.18),
                "xticks": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
                "legend_ncols": 1,
                "legend_loc": "upper left",
                "legend_bbox": (0.02, -0.24),
            },
        ],
        fig3_path,
    )
    outputs.append(fig3_path)

    # ------------------------------------------------------------------
    # Fig 4a & 4b: White-bordered per-level heatmaps (ophthal_review style)
    # ------------------------------------------------------------------
    heatmap_specs = [
        ("m10b_bc_rl", "M10b: BC + RL (Imitation + RL)"),
        ("m14_sota_spo_drc_tta", "M14: SPO + HL-Gauss + TTA (Pure RL)"),
        ("m14_sota_spo_drc", "M14: SPO + HL-Gauss + DRC (Pure RL)"),
        ("m15_sota_simbav2", "M15: SimBaV2 + SPO (Pure RL)"),
        ("m17_sota_drc_gru", "M17: DRC-GRU + SPO (Pure RL)"),
        ("m16_sota_pqn_btr", "M16: PQN-BTR (Off-Policy RL)"),
        ("m13_pure_exitsil_drc_tta", "M13: ExIt-SIL + DRC + TTA (Pure RL)"),
        ("m13_pure_exitsil_drc", "M13: ExIt-SIL + DRC (Pure RL)"),
        ("m10a_pure_drc", "M10a: ZPD + SIL + DRC (Pure RL)"),
        ("m9_drc_d4_decoupled", "M9: DRC Planning + D4"),
        ("m3_maskable_coord_rehearsal", "M3: Maskable + CoordSpatial"),
        ("m1_coord_rehearsal", "M1: CoordSpatial + Rehearsal"),
        ("mixed_ppo", "Mixed PPO (Baseline)"),
        ("seq_ppo", "Seq PPO (Baseline)"),
        ("random", "Random"),
    ]
    fig4a_path = out_dir / "fig4a_heatmap_test.png"
    plot_level_heatmap(
        summary,
        "dataset_eval",
        fig4a_path,
        method_specs=heatmap_specs,
        cmap="Blues",
        show_mean_col=True,
        separator_after_row=0,
        imitation_row=0,
        bold_row=1,
        title="Maze-v1 Test — Per-Level Win Rate (%)",
    )
    outputs.append(fig4a_path)

    fig4b_path = out_dir / "fig4b_heatmap_ood_ca.png"
    plot_level_heatmap(
        summary,
        "ood_eval",
        fig4b_path,
        method_specs=heatmap_specs,
        cmap="Blues",
        show_mean_col=True,
        separator_after_row=0,
        imitation_row=0,
        bold_row=1,
        title="OOD Cellular Automata — Per-Level Win Rate (%)",
    )
    outputs.append(fig4b_path)

    # ------------------------------------------------------------------
    # Fig 5: Multi-axis polygonal radar chart (VIGIL style, 5 clean paradigms)
    # ------------------------------------------------------------------
    radar_axes = [
        "Test Win (%)",
        "Unseen BSP (%)",
        "OOD Cave (%)",
        "Test SPL (×100)",
        "Test Hard\nL7–L9 (%)",
        "OOD Hard\nL7–L9 (%)",
    ]
    radar_cfg = [
        ("seq_ppo", "Seq PPO (Baseline)", PALETTE["red_strong"], "-", 2.1, 0.07, 3, False),
        ("m3_maskable_coord_rehearsal", "M3: Maskable + Coord", PALETTE["green_deep"], "-", 2.1, 0.06, 4, False),
        ("m13_pure_exitsil_drc", "M13: ExIt-SIL (Pure RL)", "#6C9BD2", "-", 2.2, 0.05, 5, False),
        ("m14_sota_spo_drc_tta", "M14: SPO + HL-Gauss + TTA (Pure RL)", PALETTE["blue_main"], "-", 3.0, 0.10, 7, True),
        ("m10b_bc_rl", "M10b: BC + RL (Imitation + RL)", PALETTE["amber_main"], "--", 2.5, 0.0, 6, False),
    ]
    radar_series = []
    for gk, lbl, col, ls, lw, fa, zo, is_bold in radar_cfg:
        if gk not in groups:
            continue
        g = groups[gk]
        vals = [
            (g["dataset_eval"]["win_rate_mean"] or 0.0) * 100.0,
            (g["procedural_eval"]["win_rate_mean"] or 0.0) * 100.0,
            (g["ood_eval"]["win_rate_mean"] or 0.0) * 100.0,
            (g["dataset_eval"]["spl_mean"] or 0.0) * 100.0,
            _hard_levels_win_rate(g, "dataset_eval"),
            _hard_levels_win_rate(g, "ood_eval"),
        ]
        radar_series.append(
            {
                "label": lbl,
                "values": vals,
                "color": col,
                "linestyle": ls,
                "linewidth": lw,
                "fill_alpha": fa,
                "zorder": zo,
                "bold_label": is_bold,
            }
        )
    fig5_path = out_dir / "fig5_multiaxis_radar.png"
    plot_multiaxis_radar(radar_axes, radar_series, fig5_path)
    outputs.append(fig5_path)

    # ------------------------------------------------------------------
    # Fig 6: Paired before-vs-after 8-fold D4-TTA comparison
    # ------------------------------------------------------------------
    tta_pairs = [
        ("M13\nSimBa", "m13_pure_exitsil_simba", "m13_pure_exitsil_simba_tta"),
        ("M13\nDRC", "m13_pure_exitsil_drc", "m13_pure_exitsil_drc_tta"),
        ("M16\nPQN-BTR", "m16_sota_pqn_btr", "m16_sota_pqn_btr_tta"),
        ("M17\nDRC-GRU", "m17_sota_drc_gru", "m17_sota_drc_gru_tta"),
        ("M15\nSimBaV2", "m15_sota_simbav2", "m15_sota_simbav2_tta"),
        ("M14\nSPO-DRC", "m14_sota_spo_drc", "m14_sota_spo_drc_tta"),
    ]
    fig6_path = out_dir / "fig6_d4tta_comparison.png"
    plot_paired_before_after(summary, tta_pairs, fig6_path, ymin=60.0)
    outputs.append(fig6_path)

    # ------------------------------------------------------------------
    # Fig 7: 2-panel data scaling sweep (20 / 40 / 80 maps per level)
    # ------------------------------------------------------------------
    pure_keys = ["scale_pure_n20", "scale_pure_n40", "m10a_pure_drc"]
    bcrl_keys = ["scale_bcrl_n20", "scale_bcrl_n40", "m10b_bc_rl"]
    ns = [20, 40, 80]
    scaling_curves = [
        (
            "Pure RL (M10a DRC)",
            ns,
            [groups[k]["dataset_eval"]["win_rate_mean"] for k in pure_keys],
            [groups[k]["ood_eval"]["win_rate_mean"] for k in pure_keys],
            PALETTE["blue_main"],
            "o",
            {
                "linestyle": "-",
                "test_stds": [groups[k]["dataset_eval"].get("win_rate_std", 0.0) for k in pure_keys],
                "ood_stds": [groups[k]["ood_eval"].get("win_rate_std", 0.0) for k in pure_keys],
            },
        ),
        (
            "BC + RL (M10b, Imitation + RL)",
            ns,
            [groups[k]["dataset_eval"]["win_rate_mean"] for k in bcrl_keys],
            [groups[k]["ood_eval"]["win_rate_mean"] for k in bcrl_keys],
            PALETTE["amber_main"],
            "s",
            {
                "linestyle": "--",
                "test_stds": [groups[k]["dataset_eval"].get("win_rate_std", 0.0) for k in bcrl_keys],
                "ood_stds": [groups[k]["ood_eval"].get("win_rate_std", 0.0) for k in bcrl_keys],
            },
        ),
    ]
    fig7_path = out_dir / "fig7_data_scaling.png"
    plot_data_scaling(scaling_curves, fig7_path, ymin=50.0)
    outputs.append(fig7_path)

    return outputs


def main(argv=None):
    default_bench, default_runs, default_out = _default_paths()
    ap = argparse.ArgumentParser(description="Generate the eight benchmark charts")
    ap.add_argument("--benchmark-dir", type=Path, default=default_bench)
    ap.add_argument("--run-summaries-dir", type=Path, default=default_runs)
    ap.add_argument("--out-dir", type=Path, default=default_out)
    args = ap.parse_args(argv)
    outputs = generate_all_charts(args.benchmark_dir, args.run_summaries_dir, args.out_dir)
    for p in outputs:
        print(f"Saved {p}")


if __name__ == "__main__":
    main()

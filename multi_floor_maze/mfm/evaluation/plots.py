"""Publication-ready minimalist figures matching the figures4papers house style."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "blue_mid": "#5C8DC4",
    "blue_light": "#8FB0D9",
    "blue_pale": "#C8D8EC",
    "blue_soft": "#B8C9E5",
    "teal_main": "#2A8C82",
    "teal": "#42949E",
    "teal_light": "#75B8B4",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "green_deep": "#5CAE5C",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#D4685F",
    "red_delta": "#B64342",
    "amber_main": "#C65D00",
    "amber_text": "#9A4700",
    "amber_fill": "#E8B878",
    "amber_edge": "#8C4A08",
    "neutral": "#CFCECE",
    "dark_gray": "#767676",
}

FONT_CANDIDATES = ("Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans")


def _select_font() -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in FONT_CANDIDATES:
        if name in available:
            return name
    return "DejaVu Sans"


def _apply_style(*, font_size: int = 16, axes_linewidth: float = 2.0):
    plt.rcParams.update(
        {
            "font.family": _select_font(),
            "font.size": font_size,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": axes_linewidth,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "hatch.linewidth": 1.1,
        }
    )


def plot_overall_bars(
    summary: dict,
    out_path: Path,
    method_specs: Sequence[tuple] | None = None,
    *,
    separator_before: int | None = None,
    bold_index: int | None = None,
):
    """Multi-panel comparison bars with a dedicated legend panel (ImmunoStruct / Cflows style).

    method_specs: optional sequence of (group_key, display_label, hex_color)
                  or (group_key, display_label, hex_color, hatch)
                  or (group_key, display_label, hex_color, hatch, edgecolor).
    """
    groups = summary["groups"]
    parsed: list[tuple[str, str, str, str, str]] = []
    if method_specs is None:
        ordered = sorted(
            groups.keys(),
            key=lambda k: groups[k].get("dataset_eval", {}).get("win_rate_mean", 0.0),
        )
        default_colors = [
            PALETTE["neutral"],
            PALETTE["red_1"],
            PALETTE["red_2"],
            PALETTE["red_strong"],
            PALETTE["green_1"],
            PALETTE["green_2"],
            PALETTE["green_3"],
            PALETTE["blue_pale"],
            PALETTE["blue_light"],
            PALETTE["blue_secondary"],
            PALETTE["blue_main"],
        ]
        for idx, k in enumerate(ordered):
            c = default_colors[min(idx, len(default_colors) - 1)]
            parsed.append((k, k, c, "", "none"))
    else:
        for spec in method_specs:
            k = spec[0]
            if k not in groups:
                continue
            lbl = spec[1]
            col = spec[2]
            hatch = spec[3] if len(spec) > 3 and spec[3] else ""
            ec = spec[4] if len(spec) > 4 and spec[4] else ("#444444" if hatch else "none")
            parsed.append((k, lbl, col, hatch, ec))

    keys = [p[0] for p in parsed]
    labels = [p[1] for p in parsed]
    colors = [p[2] for p in parsed]
    hatches = [p[3] for p in parsed]
    edgecolors = [p[4] for p in parsed]

    metrics = [
        ("dataset_eval", "win_rate", 100.0, r"Maze-v1 Test (%) $\uparrow$", (0, 105), [0, 20, 40, 60, 80, 100], (0, 100)),
        ("procedural_eval", "win_rate", 100.0, r"Unseen BSP (%) $\uparrow$", (0, 105), [0, 20, 40, 60, 80, 100], (0, 100)),
        ("ood_eval", "win_rate", 100.0, r"OOD Cave (%) $\uparrow$", (0, 105), [0, 20, 40, 60, 80, 100], (0, 100)),
        ("dataset_eval", "spl", 1.0, r"Test SPL $\uparrow$", (0.0, 1.05), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], (0.0, 1.0)),
    ]
    present = [
        m
        for m in metrics
        if any(
            m[0] in groups[k] and groups[k][m[0]].get(f"{m[1]}_mean") is not None
            for k in keys
        )
    ]

    _apply_style(font_size=20, axes_linewidth=2.6)
    n_metrics = len(present)
    width_ratios = [1.0] * n_metrics + [1.14]
    fig = plt.figure(figsize=(5.5 * n_metrics + 6.4, 6.2))
    gs = gridspec.GridSpec(1, n_metrics + 1, width_ratios=width_ratios, wspace=0.28)

    x = np.arange(len(keys), dtype=float)
    sep_x: float | None = None
    if separator_before is not None and 0 < separator_before < len(keys):
        x[separator_before:] += 0.48
        sep_x = float(x[separator_before - 1] + x[separator_before]) / 2.0

    for i, (suite, field, scale, ylabel, ylim, yticks, ybounds) in enumerate(present):
        ax = fig.add_subplot(gs[i])
        means = [
            (groups[k].get(suite, {}).get(f"{field}_mean") or 0.0) * scale
            for k in keys
        ]
        stds = [
            (groups[k].get(suite, {}).get(f"{field}_std") or 0.0) * scale
            for k in keys
        ]
        has_err = any(s > 0 for s in stds)
        for j in range(len(keys)):
            ax.bar(
                x[j],
                means[j],
                width=0.78,
                yerr=stds[j] if (has_err and stds[j] > 0) else None,
                capsize=3.5,
                error_kw={"elinewidth": 1.4, "capthick": 1.4, "ecolor": "#222222"},
                color=colors[j],
                edgecolor=edgecolors[j],
                linewidth=1.1 if edgecolors[j] != "none" else 0.0,
                hatch=hatches[j],
            )
        if sep_x is not None:
            ax.axvline(sep_x, color="#BDBDBD", linestyle="--", linewidth=1.35, ymin=0.0, ymax=ybounds[1] / ylim[1], zorder=0)
        ax.set_xticks([])
        ax.set_xlim(x[0] - 0.68, x[-1] + 0.68)
        ax.set_ylim(ylim)
        ax.set_yticks(yticks)
        ax.spines["left"].set_bounds(*ybounds)
        ax.set_ylabel(ylabel, fontsize=23, labelpad=8)
        ax.tick_params(axis="y", labelsize=18, length=6, width=2.0)

    ax_leg = fig.add_subplot(gs[n_metrics])
    handles: list = []
    bold_leg_pos: int | None = None
    sep_leg_pos: int | None = None
    for j in range(len(keys)):
        if separator_before is not None and j == separator_before:
            sep_leg_pos = len(handles)
            handles.append(
                Line2D(
                    [0, 1],
                    [0, 0],
                    color="#BDBDBD",
                    linestyle="--",
                    linewidth=1.4,
                    label="Imitation Reference",
                )
            )
        if bold_index is not None and j == bold_index:
            bold_leg_pos = len(handles)
        handles.append(
            Patch(
                facecolor=colors[j],
                edgecolor=edgecolors[j] if edgecolors[j] != "none" else "none",
                linewidth=1.0 if edgecolors[j] != "none" else 0.0,
                hatch=hatches[j],
                label=labels[j],
            )
        )
    leg = ax_leg.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(-0.06, 0.5),
        fontsize=17,
        frameon=False,
        handlelength=1.8,
        handleheight=0.95,
        labelspacing=0.42,
    )
    texts = leg.get_texts()
    if bold_leg_pos is not None and bold_leg_pos < len(texts):
        texts[bold_leg_pos].set_fontweight("bold")
    if sep_leg_pos is not None and sep_leg_pos < len(texts):
        texts[sep_leg_pos].set_color("#666666")
        texts[sep_leg_pos].set_fontsize(14.5)
        texts[sep_leg_pos].set_style("italic")
    ax_leg.set_axis_off()

    fig.subplots_adjust(left=0.045, right=0.99, top=0.95, bottom=0.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_horizontal_ablation(
    summary: dict,
    out_path: Path,
    step_specs: Sequence[tuple[str, str]],
    *,
    base_rgb: tuple[float, float, float] = (0.0588, 0.3020, 0.5725),
    alpha_range: tuple[float, float] = (0.26, 1.0),
    separator_before: int | None = None,
    bold_top: bool = True,
):
    """Three-panel horizontal alpha-gradient ablation chart (ImmunoStruct bars_ablation_IEDB style).

    step_specs: ordered bottom-to-top [(group_key, display_label), ...], so the full
                system sits at the top in full anchor blue (alpha=1.0).
    """
    groups = summary["groups"]
    valid = [(k, lbl) for k, lbl in step_specs if k in groups]
    n = len(valid)
    keys = [k for k, _ in valid]
    labels = [lbl for _, lbl in valid]

    alphas = np.linspace(alpha_range[0], alpha_range[1], n)
    bar_colors = [(*base_rgb, float(a)) for a in alphas]

    panels = [
        ("dataset_eval", r"Maze-v1 Test (%) $\uparrow$"),
        ("procedural_eval", r"Unseen BSP (%) $\uparrow$"),
        ("ood_eval", r"OOD Cave (%) $\uparrow$"),
    ]

    _apply_style(font_size=16, axes_linewidth=2.4)
    fig_h = max(6.4, 0.58 * n + 1.5)
    fig, axes = plt.subplots(1, 3, figsize=(18.8, fig_h), sharey=True)

    y = np.arange(n, dtype=float)
    sep_y: float | None = None
    if separator_before is not None and 0 < separator_before < n:
        y[separator_before:] += 0.58
        sep_y = float(y[separator_before - 1] + y[separator_before]) / 2.0

    for idx, (suite, xlabel) in enumerate(panels):
        ax = axes[idx]
        means = np.array(
            [(groups[k].get(suite, {}).get("win_rate_mean") or 0.0) * 100.0 for k in keys],
            dtype=float,
        )
        stds = np.array(
            [(groups[k].get(suite, {}).get("win_rate_std") or 0.0) * 100.0 for k in keys],
            dtype=float,
        )
        for j in range(n):
            ax.barh(
                y[j],
                means[j],
                height=0.72,
                xerr=stds[j] if stds[j] > 0 else None,
                color=bar_colors[j],
                ecolor="#222222",
                capsize=3.5,
                error_kw={"elinewidth": 1.4, "capthick": 1.4},
            )
            text_x = means[j] + (stds[j] if stds[j] > 0 else 0.0) + 1.8
            ax.text(
                text_x,
                y[j],
                f"{means[j]:.1f}%",
                va="center",
                ha="left",
                fontsize=13.5,
                fontweight="bold" if (bold_top and j == n - 1) else "normal",
                color="#111111",
            )
        if sep_y is not None:
            ax.axhline(sep_y, color="#BDBDBD", linestyle="--", linewidth=1.25, xmin=0.0, xmax=100.0 / 120.0, zorder=0)

        ax.set_xlim(0, 120)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xticklabels(["0", "20", "40", "60", "80", "100"], fontsize=15)
        ax.spines["bottom"].set_bounds(0, 100)
        ax.set_ylim(y[0] - 0.6, y[-1] + 0.65)
        ax.spines["left"].set_bounds(y[0] - 0.55, y[-1] + 0.55)
        ax.set_xlabel(xlabel, fontsize=19, labelpad=10)
        ax.tick_params(axis="x", length=6, width=1.8)
        if idx == 0:
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=14.5)
            if bold_top and n > 0:
                ax.get_yticklabels()[-1].set_fontweight("bold")
            ax.tick_params(axis="y", length=5, width=1.8)
        else:
            ax.tick_params(axis="y", length=0)

    fig.subplots_adjust(wspace=0.14)
    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_level_heatmap(
    summary: dict,
    suite: str,
    out_path: Path,
    method_specs: Sequence[tuple[str, str]] | None = None,
    cmap: str = "Blues",
    *,
    show_mean_col: bool = False,
    separator_after_row: int | None = None,
    bold_row: int | None = None,
    imitation_row: int | None = None,
    title: str | None = None,
):
    """Minimalist white-bordered per-level heatmap (ophthal_review composition style)."""
    groups = summary["groups"]
    if method_specs is None:
        ordered = sorted(
            [k for k in groups if suite in groups[k]],
            key=lambda k: groups[k][suite].get("win_rate_mean", 0.0),
            reverse=True,
        )
        method_specs = [(k, k) for k in ordered]
    else:
        method_specs = [
            (k, lbl) for k, lbl in method_specs if k in groups and suite in groups[k]
        ]

    levels = [str(i) for i in range(1, 10)]
    n_rows = len(method_specs)
    n_cols = 10 if show_mean_col else 9
    mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    for r, (k, _) in enumerate(method_specs):
        pl = groups[k][suite]["per_level"]
        for c, lvl in enumerate(levels):
            mat[r, c] = pl.get(lvl, {}).get("win_rate_mean", 0.0) * 100.0
        if show_mean_col:
            mat[r, 9] = groups[k][suite].get("win_rate_mean", 0.0) * 100.0

    _apply_style(font_size=15, axes_linewidth=1.5)
    fig_w = 12.6 if show_mean_col else 11.5
    fig_h = max(4.2, n_rows * 0.56 + (1.6 if title else 1.2))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=100.0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    col_labels = [f"L{i}" for i in range(1, 10)] + (["Mean"] if show_mean_col else [])
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=15)
    if show_mean_col:
        ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([lbl for _, lbl in method_specs], fontsize=14.5)
    yticklabels = ax.get_yticklabels()
    if imitation_row is not None and 0 <= imitation_row < len(yticklabels):
        yticklabels[imitation_row].set_color(PALETTE["amber_text"])
        yticklabels[imitation_row].set_style("italic")
    if bold_row is not None and 0 <= bold_row < len(yticklabels):
        yticklabels[bold_row].set_fontweight("bold")

    # White borders between cells (exact ophthal_review style)
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0, pad=8)

    if show_mean_col:
        ax.axvline(8.5, color="white", linewidth=5.5, zorder=3)
    if separator_after_row is not None and 0 <= separator_after_row < n_rows - 1:
        ax.axhline(separator_after_row + 0.5, color="white", linewidth=8.5, zorder=3)
        ax.axhline(
            separator_after_row + 0.5,
            color=PALETTE["amber_main"],
            linestyle="--",
            linewidth=1.6,
            zorder=4,
        )

    for r in range(n_rows):
        for c in range(n_cols):
            val = mat[r, c]
            txt_color = "white" if val >= 64.0 else "#111111"
            txt = f"{val:.1f}" if (show_mean_col and c == 9) else f"{val:.0f}"
            ax.text(
                c,
                r,
                txt,
                ha="center",
                va="center",
                color=txt_color,
                fontsize=13.5,
                fontweight="bold" if (show_mean_col and c == 9) else "normal",
            )

    if title:
        ax.set_title(title, fontsize=18, pad=14, fontweight="normal")

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2.8%", pad=0.18)
    cbar = fig.colorbar(im, cax=cax)
    cbar.outline.set_visible(False)
    cbar.set_ticks([0, 25, 50, 75, 100])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=14, length=4, width=1.2)

    fig.tight_layout(pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _extract_curve_series(
    dirs: Sequence[Path],
    max_millions: float | None,
    min_evals: int,
) -> tuple[list[float], np.ndarray] | None:
    curves: list[tuple[list[float], list[float]]] = []
    for d in dirs:
        sp = Path(d) / "summary.json"
        if not sp.is_file():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        evals = data.get("evaluations", [])
        if not evals:
            continue
        pts = [
            (e["timesteps"] / 1e6, e["mean_win_rate"] * 100.0)
            for e in evals
            if max_millions is None or (e["timesteps"] / 1e6) <= max_millions + 0.05
        ]
        if len(pts) < min_evals:
            continue
        curves.append(([p[0] for p in pts], [p[1] for p in pts]))
    if not curves:
        return None
    k = min(len(xs) for xs, _ in curves)
    steps_ref = curves[0][0][:k]
    arr = np.array([ys[:k] for _, ys in curves], dtype=np.float64)
    return steps_ref, arr


def _plot_curve_panel(
    ax: plt.Axes,
    series: Sequence[tuple],
    *,
    max_millions: float | None = None,
) -> tuple[float, int | None]:
    max_x_seen = 0.0
    bold_idx: int | None = None
    plotted_count = 0
    for item in series:
        label, dirs, color, ls = item[0], item[1], item[2], item[3]
        opts = item[4] if len(item) > 4 and isinstance(item[4], dict) else {}
        extracted = _extract_curve_series(dirs, max_millions, opts.get("min_evals", 1))
        if extracted is None:
            continue
        steps_ref, arr = extracted
        max_x_seen = max(max_x_seen, max(steps_ref))
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)

        marker = opts.get("marker", "o")
        lw = opts.get("linewidth", 2.4)
        ms = opts.get("markersize", 5.8)
        alpha = opts.get("alpha", 0.94)
        zorder = opts.get("zorder", 3)
        show_seeds = opts.get("show_seeds", False)

        if show_seeds and len(arr) > 1:
            for row in arr:
                ax.plot(
                    steps_ref,
                    row,
                    linestyle=":",
                    linewidth=1.35,
                    color=color,
                    alpha=0.38,
                    zorder=max(1, zorder - 1),
                    label="_nolegend_",
                )
        elif len(arr) > 1:
            ax.fill_between(
                steps_ref,
                np.clip(mean - std, 0.0, 100.0),
                np.clip(mean + std, 0.0, 100.0),
                color=color,
                alpha=opts.get("band_alpha", 0.13),
                linewidth=0,
                zorder=max(1, zorder - 1),
            )

        ax.plot(
            steps_ref,
            mean,
            linestyle=ls,
            linewidth=lw,
            marker=marker,
            markersize=ms,
            alpha=alpha,
            color=color,
            label=label,
            zorder=zorder,
        )
        if opts.get("bold_label"):
            bold_idx = plotted_count
        plotted_count += 1

    return max_x_seen, bold_idx


def plot_learning_curves(
    series: Sequence[tuple],
    out_path: Path,
    max_millions: float | None = None,
):
    """Single-panel minimalist validation curves over environment timesteps."""
    _apply_style(font_size=16, axes_linewidth=2.2)
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    max_x_seen, bold_idx = _plot_curve_panel(ax, series, max_millions=max_millions)

    ax.set_xlabel("Training Timesteps (Millions)", fontsize=18, labelpad=10)
    ax.set_ylabel(r"Validation Win Rate (%) $\uparrow$", fontsize=18, labelpad=10)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_bounds(0, 100)
    if max_x_seen > 0:
        ax.set_xlim(-0.08, max(max_x_seen + 0.18, 0.5))
    ax.tick_params(labelsize=15, length=6, width=1.8)
    leg = ax.legend(
        bbox_to_anchor=(1.02, 0.5),
        loc="center left",
        fontsize=13.5,
        frameon=False,
        handlelength=2.4,
        labelspacing=0.55,
    )
    if bold_idx is not None and bold_idx < len(leg.get_texts()):
        leg.get_texts()[bold_idx].set_fontweight("bold")

    fig.tight_layout(pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_learning_curves_two_panel(
    panel_configs: Sequence[dict],
    out_path: Path,
):
    """Two-panel minimalist validation curves (MACL / VIGIL style), eliminating curve crowding.

    panel_configs: 2 dicts, each with keys:
        'title', 'series', 'max_millions', 'xticks', 'xlim', 'xbound', and optional 'legend_loc'.
    """
    _apply_style(font_size=16, axes_linewidth=2.2)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.6), sharey=True)

    for idx, (ax, cfg) in enumerate(zip(axes, panel_configs)):
        _, bold_idx = _plot_curve_panel(
            ax,
            cfg["series"],
            max_millions=cfg.get("max_millions"),
        )
        ax.set_title(cfg["title"], fontsize=17.5, pad=12)
        ax.set_xlabel("Training Timesteps (Millions)", fontsize=17, labelpad=8)
        if idx == 0:
            ax.set_ylabel(r"Validation Win Rate (%) $\uparrow$", fontsize=17, labelpad=10)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.spines["left"].set_bounds(0, 100)
        if "xlim" in cfg:
            ax.set_xlim(*cfg["xlim"])
        if "xticks" in cfg:
            ax.set_xticks(cfg["xticks"])
        ax.tick_params(labelsize=14.5, length=6, width=1.8)

        leg = ax.legend(
            loc=cfg.get("legend_loc", "upper left"),
            bbox_to_anchor=cfg.get("legend_bbox", (0.02, -0.22)),
            ncols=cfg.get("legend_ncols", 1),
            fontsize=13.2,
            frameon=False,
            handlelength=2.4,
            columnspacing=1.2,
            labelspacing=0.42,
        )
        if bold_idx is not None and bold_idx < len(leg.get_texts()):
            leg.get_texts()[bold_idx].set_fontweight("bold")

    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.33, wspace=0.14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_multiaxis_radar(
    axis_labels: Sequence[str],
    method_series: Sequence[dict],
    out_path: Path,
    *,
    contour_levels: Sequence[float] = (25.0, 50.0, 75.0, 100.0),
):
    """Minimalist polygonal radar chart (VIGIL comparison_radar style).

    method_series: list of dicts with keys:
        'label', 'values' (in [0, 100]), 'color', and optional 'linestyle', 'linewidth',
        'fill_alpha', 'zorder', 'bold_label'.
    """
    _apply_style(font_size=15, axes_linewidth=2.0)
    n_axes = len(axis_labels)
    angles = np.linspace(2 * np.pi, 0, n_axes, endpoint=False)
    angles_closed = np.append(angles, angles[0])

    fig = plt.figure(figsize=(10.8, 7.4))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks([])
    ax.set_xticks(angles)
    ax.set_xticklabels([])

    # Radial spokes
    for a in angles:
        ax.plot([a, a], [0.0, 100.0], color="#B0B0B0", linewidth=0.65, zorder=1)

    # Polygonal concentric gridlines (signature VIGIL style)
    for lvl in contour_levels:
        is_outer = lvl == max(contour_levels)
        ax.plot(
            angles_closed,
            np.full_like(angles_closed, lvl),
            color="#222222" if is_outer else "#777777",
            linewidth=1.05 if is_outer else 0.55,
            zorder=2,
        )

    # Method polygons
    bold_idx: int | None = None
    for idx, item in enumerate(method_series):
        vals = np.asarray(item["values"], dtype=float)
        vals_closed = np.append(vals, vals[0])
        col = item["color"]
        ls = item.get("linestyle", "-")
        lw = item.get("linewidth", 2.2)
        fa = item.get("fill_alpha", 0.05)
        zo = item.get("zorder", 4)
        ax.plot(
            angles_closed,
            vals_closed,
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=item["label"],
            zorder=zo,
        )
        if fa > 0:
            ax.fill(angles_closed, vals_closed, color=col, alpha=fa, zorder=zo - 1)
        ax.scatter(angles, vals, color=col, s=28 if lw >= 2.6 else 18, zorder=zo + 1, edgecolors="none")
        if item.get("bold_label"):
            bold_idx = idx

    # Radial scale ticks along the 30-deg clockwise bisector with crisp white halo (zero strike-through)
    bisector_angle = angles[0] - np.pi / n_axes
    cos_half = np.cos(np.pi / n_axes)
    for lvl in contour_levels:
        r_edge = lvl * cos_half
        ax.text(
            bisector_angle,
            r_edge,
            f"{int(lvl)}",
            fontsize=11.0,
            color="#444444",
            ha="center",
            va="center",
            zorder=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.90},
        )

    # Axis labels outside outer hexagon
    for angle, label in zip(angles, axis_labels):
        sin_a = np.sin(angle)
        cos_a = np.cos(angle)
        r_label = 112.5 + 3.5 * abs(sin_a)
        ha = "center"
        if sin_a < -0.25:
            ha = "left"
        elif sin_a > 0.25:
            ha = "right"
        va = "center"
        if cos_a > 0.85:
            va = "bottom"
            r_label = 109.0
        elif cos_a < -0.85:
            va = "top"
            r_label = 109.0
        ax.text(
            angle,
            r_label,
            label,
            fontsize=14.5,
            ha=ha,
            va=va,
            color="#111111",
            clip_on=False,
        )

    leg = ax.legend(
        loc="center left",
        bbox_to_anchor=(1.13, 0.5),
        fontsize=13.5,
        frameon=False,
        handlelength=2.3,
        labelspacing=0.68,
    )
    if bold_idx is not None and bold_idx < len(leg.get_texts()):
        leg.get_texts()[bold_idx].set_fontweight("bold")

    fig.tight_layout(pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)


def plot_paired_before_after(
    summary: dict,
    pairs: Sequence[tuple[str, str, str]],
    out_path: Path,
    *,
    before_label: str = "Base (1× Eval)",
    after_label: str = "+ 8-fold D4-TTA",
    before_color: str = PALETTE["blue_soft"],
    after_color: str = PALETTE["blue_main"],
    ymin: float | None = None,
):
    """Three-panel paired before-vs-after bars with crisp delta tags (CellSpliceNet / MACL style).

    pairs: list of (display_name, base_group_key, after_group_key).
    """
    groups = summary["groups"]
    valid = [(lbl, b, a) for lbl, b, a in pairs if b in groups and a in groups]
    n = len(valid)

    panels = [
        ("dataset_eval", "Maze-v1 Test (%)"),
        ("procedural_eval", "Unseen BSP (%)"),
        ("ood_eval", "OOD Cave (%)"),
    ]

    # Dynamic zoomed lower bound if not explicitly provided (figures4papers convention)
    if ymin is None:
        all_lows = []
        for suite, _ in panels:
            for _, b, a in valid:
                for gk in (b, a):
                    m = groups[gk][suite]["win_rate_mean"] * 100.0
                    s = (groups[gk][suite].get("win_rate_std") or 0.0) * 100.0
                    all_lows.append(m - s)
        min_val = min(all_lows) if all_lows else 0.0
        ymin = 60.0 if min_val >= 65.0 else 0.0

    _apply_style(font_size=16, axes_linewidth=2.4)
    fig_w = max(18.5, 3.55 * n)
    fig, axes = plt.subplots(1, 3, figsize=(fig_w, 5.5), sharey=True)
    spacing = 1.16 if n >= 6 else 1.0
    x = np.arange(n, dtype=float) * spacing
    width = 0.36
    ymax = 108.0 if ymin >= 50.0 else 114.0
    yticks = list(range(int(ymin), 101, 10 if ymin >= 50.0 else 20))

    for idx, (suite, title) in enumerate(panels):
        ax = axes[idx]
        b_means = np.array([groups[b][suite]["win_rate_mean"] * 100.0 for _, b, _ in valid])
        b_stds = np.array([(groups[b][suite].get("win_rate_std") or 0.0) * 100.0 for _, b, _ in valid])
        a_means = np.array([groups[a][suite]["win_rate_mean"] * 100.0 for _, _, a in valid])
        a_stds = np.array([(groups[a][suite].get("win_rate_std") or 0.0) * 100.0 for _, _, a in valid])

        ax.bar(
            x - width / 2 - 0.02,
            b_means - ymin,
            bottom=ymin,
            width=width,
            yerr=np.where(b_stds > 0, b_stds, np.nan),
            capsize=3.5,
            error_kw={"elinewidth": 1.3, "capthick": 1.3, "ecolor": "#222222"},
            color=before_color,
            label=before_label,
        )
        ax.bar(
            x + width / 2 + 0.02,
            a_means - ymin,
            bottom=ymin,
            width=width,
            yerr=np.where(a_stds > 0, a_stds, np.nan),
            capsize=3.5,
            error_kw={"elinewidth": 1.3, "capthick": 1.3, "ecolor": "#222222"},
            color=after_color,
            label=after_label,
        )

        delta_pad = 1.4 if ymin >= 50.0 else 2.4
        for j in range(n):
            delta = a_means[j] - b_means[j]
            peak_y = max(b_means[j] + b_stds[j], a_means[j] + a_stds[j])
            if delta >= 0.05:
                sign_txt = f"+{delta:.1f}"
            elif delta <= -0.05:
                sign_txt = f"\u2212{abs(delta):.1f}"
            else:
                sign_txt = "0.0"

            if delta >= 0.5:
                txt_col, fw = PALETTE["blue_main"], "bold"
            elif delta <= -0.5:
                txt_col, fw = PALETTE["red_delta"], "bold"
            else:
                txt_col, fw = PALETTE["dark_gray"], "normal"

            ax.text(
                x[j],
                peak_y + delta_pad,
                sign_txt,
                ha="center",
                va="bottom",
                fontsize=13.5,
                fontweight=fw,
                color=txt_col,
            )

        ax.set_title(title, fontsize=19, pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _, _ in valid], fontsize=12.4 if n >= 6 else 13.5)
        ax.set_xlim(x[0] - 0.65, x[-1] + 0.65)
        ax.set_ylim(ymin, ymax)
        ax.set_yticks(yticks)
        ax.spines["left"].set_bounds(ymin, 100.0)
        ax.tick_params(axis="y", labelsize=15, length=6, width=1.8)
        ax.tick_params(axis="x", length=0, pad=8)
        if idx == 0:
            ax.set_ylabel(r"Win Rate (%) $\uparrow$", fontsize=19, labelpad=10)

    handles = [
        Patch(facecolor=before_color, edgecolor="none", label=before_label),
        Patch(facecolor=after_color, edgecolor="none", label=after_label),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncols=2,
        fontsize=17,
        frameon=False,
        columnspacing=2.0,
        handlelength=1.8,
    )

    fig.tight_layout(pad=1.6, rect=(0, 0.06, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_data_scaling(
    curves: Sequence[tuple],
    out_path: Path,
    *,
    ymin: float | None = None,
):
    """Two-panel data scaling sweep (RNAGenScape results_sweep style).

    curves: sequence of (label, ns, test_rates, ood_rates, color, marker)
            or optionally (label, ns, test_rates, ood_rates, color, marker, opts_dict)
            where rates are in [0, 1] and opts_dict may specify 'test_stds', 'ood_stds',
            'linestyle'.
    """
    if ymin is None:
        all_vals = [v * 100.0 for item in curves for v in (*item[2], *item[3])]
        ymin = 50.0 if (all_vals and min(all_vals) >= 60.0) else 0.0

    _apply_style(font_size=15, axes_linewidth=2.2)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    panels = [
        (axes[0], 2, "test_stds", r"Maze-v1 Test Win Rate (%) $\uparrow$"),
        (axes[1], 3, "ood_stds", r"OOD Cave Win Rate (%) $\uparrow$"),
    ]
    xticks = sorted({n for item in curves for n in item[1]})
    yticks = list(range(int(ymin), 101, 10 if ymin >= 50.0 else 20))
    for idx, (ax, field_idx, std_key, ylabel) in enumerate(panels):
        for item in curves:
            label, ns, color, marker = item[0], item[1], item[4], item[5]
            opts = item[6] if len(item) > 6 and isinstance(item[6], dict) else {}
            ls = opts.get("linestyle", "-")
            ys = [v * 100.0 for v in item[field_idx]]
            stds = opts.get(std_key)
            ax.plot(
                ns,
                ys,
                linestyle=ls,
                linewidth=2.8,
                marker=marker,
                markersize=6.8,
                alpha=0.94,
                color=color,
                label=label,
                zorder=4,
            )
            if stds is not None:
                for xi, yi, si in zip(ns, ys, stds):
                    if si and si > 0:
                        ax.errorbar(
                            xi,
                            yi,
                            yerr=si * 100.0,
                            fmt="none",
                            ecolor=color,
                            elinewidth=1.6,
                            capsize=4.5,
                            capthick=1.6,
                            alpha=0.90,
                            zorder=5,
                        )
        ax.set_ylim(ymin, 105)
        ax.set_yticks(yticks)
        ax.spines["left"].set_bounds(ymin, 100.0)
        ax.set_xticks(xticks)
        ax.set_xlim(min(xticks) - 5, max(xticks) + 5)
        ax.set_xlabel("Training Maps per Level", fontsize=16, labelpad=8)
        ax.set_ylabel(ylabel, fontsize=15.5, labelpad=8)
        ax.tick_params(labelsize=14, length=5, width=1.6)
        if idx == 1:
            ax.legend(loc="lower right", fontsize=13.2, frameon=False, handlelength=2.2)

    fig.tight_layout(pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate minimalist figures4papers-style charts")
    ap.add_argument("--summary", type=Path, required=True, help="Path to benchmark summary.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory for output PNGs")
    args = ap.parse_args(argv)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    plot_overall_bars(summary, args.out_dir / "fig1_overall_comparison.png")
    plot_level_heatmap(summary, "dataset_eval", args.out_dir / "fig4a_heatmap_test.png")
    if any("ood_eval" in g for g in summary["groups"].values()):
        plot_level_heatmap(summary, "ood_eval", args.out_dir / "fig4b_heatmap_ood_ca.png")
    print(f"Saved charts to {args.out_dir}")


if __name__ == "__main__":
    main()

"""Architecture figures drawn with real observations and activations.

The tensors come from :mod:`mfm.evaluation.arch_samples`, which replays the
README Level 9 map (``L09_S0009``) with the ``best`` checkpoint of each method.

Run from multi_floor_maze with ``python -m mfm.evaluation.generate_arch_diagrams``.
Add ``--refresh`` to replay the checkpoints again.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb

from mfm.evaluation import arch_samples
from mfm.evaluation.figure_style import (
    INK,
    MUTED,
    PAL,
    RED,
    Canvas,
    cmap,
    curve_path,
    grid_image,
    heat_rgb,
    overlay,
    plane_rgb,
)

OUT_DIR = Path(__file__).resolve().parents[3] / "docs" / "figures" / "architectures"

# Observation channel -> colour used on its tensor slice card.
CHANNELS = [
    (0, "#5B6270"),   # wall
    (15, "#8BCF8B"),  # visited
    (6, "#E0B400"),   # key
    (2, "#C65D00"),   # door
    (10, "#B64342"),  # patrol
    (11, "#B64342"),  # chaser
    (12, "#B64342"),  # sniper
    (3, "#42949E"),   # stairs up
    (4, "#42949E"),   # stairs down
    (5, "#9A4D8E"),   # goal
    (7, "#5FA862"),   # health
    (9, "#0F4D92"),   # agent
]
ACTION_COLORS = ["#3775BA"] * 4 + ["#E9A6A1"] * 4 + ["#B8B8B8"] * 2
ACTION_LABELS = ["↑", "↓", "←", "→", "fire ↑", "fire ↓", "fire ←", "fire →", "dash", "stay"]
FRAME_EDGES = ["#9A4D8E", "#C9A227", "#5FA862", "#3775BA"]
SLICE_BGS = ["#EFF4FA", "#EFF8F0", "#FDF8E6", "#FBEFEE", "#F3EDF6"]


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def cards(visual: np.ndarray, crop: np.ndarray, n: int = 5, frames: int = 1) -> tuple[list, list]:
    """Back cards are real channel planes of the newest frame; front card is the rendered view."""
    c = visual.shape[0] // frames
    newest = visual[-c:]
    chosen = [(ch, col) for ch, col in CHANNELS if newest[ch].any()][:n]
    imgs = [
        grid_image(plane_rgb(newest[ch], col, bg=SLICE_BGS[k % len(SLICE_BGS)]), px=12)
        for k, (ch, col) in enumerate(reversed(chosen))
    ]
    edges = [INK] * len(imgs)
    if frames > 1:
        older = [
            grid_image(plane_rgb(visual[f * c], "#8A919E", bg=SLICE_BGS[f % len(SLICE_BGS)]), px=12)
            for f in range(frames - 1)
        ]
        imgs = older + imgs
        edges = FRAME_EDGES[: frames - 1] + edges
    return imgs + [crop], edges + [INK]


def walls_of(visual, frames=1):
    return visual[-(visual.shape[0] // frames)]


def floor_window(cv, floor, pos, x, y, size, color=RED):
    """Draw a floor render and mark the agent's 9x9 egocentric window."""
    cv.image(floor, x, y, size, size)
    n = floor.shape[0] / 48
    cell = size / n
    ax, ay = pos[0], pos[1]
    wx, wy = x + (ax - 4) * cell, y + (n - (ay + 5)) * cell
    x0, y0 = max(wx, x), max(wy, y)
    x1, y1 = min(wx + 9 * cell, x + size), min(wy + 9 * cell, y + size)
    cv.box(x0, y0, x1 - x0, y1 - y0, fill="none", edge=color, lw=2.0, r=0.02, z=6, dashed=True)


def action_legend(cv, x, y, size=9.5):
    """Compact 3-colour key for the 10-action policy bar charts."""
    items = [("#3775BA", "move"), ("#E9A6A1", "shoot"), ("#B8B8B8", "dash/stay")]
    cx = x
    for col, lab in items:
        cv.box(cx, y - 0.06, 0.14, 0.12, fill=col, edge=INK, lw=0.7, r=0.02)
        cv.text(cx + 0.19, y, lab, size=size, color=MUTED, ha="left")
        cx += 0.19 + len(lab) * 0.072 + 0.18


def block_chain(cv, x, y, labels, colors, w=0.38, h=1.02, gap=0.14, size=10.5):
    """CV-RL style row of upright blocks joined by short arrows; returns the right edge."""
    for k, (lab, col) in enumerate(zip(labels, colors)):
        bx = x + k * (w + gap)
        cv.box(bx, y - h / 2, w, h, color=col, r=0.07, lw=1.2)
        cv.text(bx + w / 2, y, lab, size=size, rotation=90, zorder=5)
        if k:
            cv.arrow([(bx - gap, y), (bx, y)], scale=8, lw=1.0)
    return x + len(labels) * (w + gap) - gap


# ─────────────────────────────────────────────────────────────────────────────
def fig_coordspatial(d):
    t = 0
    vis, crop = d["m1/visual"][t], d["m1/crops"][t]
    cv = Canvas(16.4, 6.2)

    # Real Level 9 floor with red egocentric window.
    floor_window(cv, d["m14/floors"][0], d["m1/positions"][t], 0.3, 1.3, 3.45)
    cv.text(2.02, 0.96, "Level 9 floor (egocentric window)", size=11.5, color=MUTED)
    cv.block_arrow(3.9, 3.02, 0.58, color="gray")

    # Real stacked observation channels + rendered 9x9 front card + vector strip.
    imgs, edges = cards(vis, crop)
    sx, sy, ss = 4.65, 2.15, 1.55
    cv.stack(imgs, sx, sy, ss, dx=0.085, dy=0.068, edges=edges)
    cv.text(sx + 0.98, sy - 0.3, r"$16\times 9\times 9$", size=13)
    cv.strip(d["m1/vector"][t], sx, 1.05, 1.95, 0.17, "gray")
    cv.text(sx + 0.97, 0.77, r"$\mathbf{v}\in\mathbb{R}^{15}$", size=12)

    split_x = 7.05
    cv.arrow([(sx + ss + 0.45, 3.02), (split_x, 3.02)], head=False)
    cv.arrow([(split_x, 3.02), (split_x, 4.95), (7.45, 4.95)])
    cv.arrow([(split_x, 3.02), (split_x, 2.1), (7.45, 2.1)])

    # Global CNN baseline (neutral grey).
    cv.title(11.3, 5.82, "Global CNN baseline", color="gray", size=13.5)
    cv.trapezoid(7.5, 4.95, 1.15, 1.05, 0.65, "CNN", color="gray")
    cv.text(8.07, 4.22, r"$32 \to 64$", size=10.5, color=MUTED)
    cv.arrow([(8.7, 4.95), (9.15, 4.95)])
    stem = d["m1/stem"][t]
    top = np.argsort(stem.reshape(64, -1).max(1))[-4:]
    gray_maps = [grid_image(heat_rgb(stem[k], "gray"), px=12) for k in top]
    cv.stack(gray_maps, 9.2, 4.48, 0.82, dx=0.065, dy=0.05)
    cv.text(9.72, 4.18, r"$64\times9\times9$", size=11)
    cv.arrow([(10.3, 4.95), (10.72, 4.95)])
    cv.box(10.75, 4.7, 1.0, 0.5, "AvgPool", color="gray", size=11.5)
    cv.text(11.25, 4.45, r"$64\times 1\times 1$", size=10.5, color=MUTED)
    cv.arrow([(11.77, 4.95), (12.22, 4.95)])
    cv.vector(12.26, 4.42, 0.22, 1.06, [PAL["gray"][0]] * 5 + ["#BDBDBD"] * 2)
    cv.box(12.16, 3.85, 0.42, 0.3, r"$\mathbf{v}$", color="gray", size=10.5, r=0.05, lw=1.0)
    cv.arrow([(12.37, 4.15), (12.37, 4.42)], color=MUTED, lw=1.1, scale=8)
    cv.arrow([(12.52, 4.95), (13.0, 4.95)])
    cv.mlp(13.12, 4.95, [4, 5, 3], 1.05, 0.92, color="gray")
    cv.arrow([(14.32, 4.95), (14.8, 4.95)])
    cv.text(15.25, 4.95, r"$\pi_\theta(a\mid o_t)$", size=13.5)

    # CoordSpatial (blue, method of interest).
    cv.title(11.3, 3.45, "CoordSpatial", color="blue", size=13.5)
    gx, gy = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9))
    coord_cards = [grid_image(heat_rgb(g + 1, "teal", vmax=2), px=12) for g in (gy, gx)]
    cv.stack(coord_cards, 7.5, 1.75, 0.62, dx=0.08, dy=0.06)
    cv.text(7.85, 1.4, r"$+\,(x, y)$", size=11.5, color=PAL["teal"][2])
    cv.arrow([(8.28, 2.1), (8.6, 2.1)])
    cv.trapezoid(8.65, 2.1, 1.15, 1.12, 0.68, "ResNet", color="blue")
    cv.text(9.22, 1.35, r"$32 \to 64$", size=10.5, color=PAL["blue"][2])
    cv.arrow([(9.85, 2.1), (10.18, 2.1)])

    fmap = [grid_image(heat_rgb(stem[k], "blue"), px=12) for k in top]
    cv.stack(fmap, 10.22, 1.54, 0.94, dx=0.075, dy=0.055)
    cv.text(10.8, 1.24, r"$64\times9\times9$", size=11)

    bx = 11.52
    cv.arrow([(11.42, 2.1), (bx, 2.1)], head=False)
    ys = (2.88, 2.1, 1.32)
    for yy in ys:
        cv.arrow([(bx, 2.1), (bx, yy), (bx + 0.28, yy)], scale=9)

    sp = d["m1/spatial"][t]
    cv.stack([grid_image(heat_rgb(sp[k], "blue"), px=14) for k in np.argsort(sp.reshape(16, -1).max(1))[-3:]],
             bx + 0.34, ys[0] - 0.19, 0.38, dx=0.05, dy=0.04)
    cv.text(bx + 0.95, ys[0] + 0.08, "spatial", size=10.5, color=PAL["blue"][2], ha="left", weight="bold")
    cv.text(bx + 0.95, ys[0] - 0.12, r"$16\times3\times3$", size=9.5, color=MUTED, ha="left")

    cv.image(grid_image(heat_rgb(d["m1/center"][t].mean(0), "green"), px=14),
             bx + 0.34, ys[1] - 0.19, 0.38, 0.38, interpolation="nearest")
    cv.text(bx + 0.95, ys[1] + 0.08, "centre", size=10.5, color=PAL["green"][2], ha="left", weight="bold")
    cv.text(bx + 0.95, ys[1] - 0.12, r"$8\times3\times3$", size=9.5, color=MUTED, ha="left")

    cv.strip(d["m1/maxpool"][t][:12], bx + 0.34, ys[2] - 0.07, 0.48, 0.14, "violet")
    cv.text(bx + 0.95, ys[2] + 0.08, "max", size=10.5, color=PAL["violet"][2], ha="left", weight="bold")
    cv.text(bx + 0.95, ys[2] - 0.12, r"$64\times1$", size=9.5, color=MUTED, ha="left")

    fx0 = 13.55
    for yy in ys:
        cv.arrow([(bx + 1.72, yy), (fx0 - 0.12, yy), (fx0 - 0.12, 2.1), (fx0, 2.1)],
                 head=yy == ys[1], scale=9)
    seg = [PAL["blue"][1]] * 4 + [PAL["green"][1]] * 3 + [PAL["violet"][1]] * 2 + [MUTED] * 2
    cv.vector(fx0, 1.5, 0.22, 1.2, [to_rgb(c) + (0.6,) for c in seg])
    cv.arrow([(fx0 + 0.26, 2.1), (14.08, 2.1)], scale=9)
    cv.mlp(14.18, 2.1, [4, 4], 0.42, 0.78, color="blue", r=0.055)
    cv.arrow([(14.68, 2.1), (14.95, 2.1)], scale=9)
    cv.bars(d["m1/probs"][t], 15.0, 1.65, 1.15, 0.9, ACTION_COLORS)
    cv.text(15.57, 1.35, r"$\pi_\theta(a\mid o_t)$", size=12.5)
    action_legend(cv, 13.85, 0.45)

    # State vector joins CoordSpatial fusion vector cleanly along the bottom.
    cv.arrow([(sx + 1.95, 1.135), (fx0 + 0.11, 1.135), (fx0 + 0.11, 1.48)], color=MUTED, lw=1.15, scale=9)
    return "arch01_baseline_vs_coordspatial", cv


# ─────────────────────────────────────────────────────────────────────────────
def fig_attention_lstm(d):
    cv = Canvas(16.4, 9.6)

    # Relational self-attention (Pre-LN Transformer over 81 cells + CLS).
    t = 21
    vis, crop = d["m4/visual"][t], d["m4/crops"][t]
    y0 = 7.15
    cv.title(0.45, 9.3, "Relational self-attention", color="violet", size=13.5, ha="left")
    imgs, edges = cards(vis, crop)
    cv.stack(imgs, 0.45, y0 - 0.65, 1.42, dx=0.075, dy=0.06, edges=edges)
    cv.text(1.3, y0 - 0.98, r"$16\times9\times9$", size=12)
    cv.strip(d["m4/vector"][t], 0.45, y0 - 1.45, 1.65, 0.15, "yellow")
    cv.text(1.28, y0 - 1.72, r"$\mathbf{v}\in\mathbb{R}^{15}$", size=11.5)

    cv.arrow([(2.32, y0 + 0.08), (2.68, y0 + 0.08)])
    cv.trapezoid(2.72, y0 + 0.08, 0.95, 1.05, 0.68, "Coord\nConv", color="blue", size=10.5)
    cv.arrow([(3.72, y0 + 0.08), (4.05, y0 + 0.08)])

    # Tokens: 81 cell tokens + yellow CLS token fed by v.
    tok_x, tok_w, tok_h = 4.1, 0.28, 0.19
    for k in range(6):
        yy = y0 + 0.92 - k * (tok_h + 0.065)
        cv.box(tok_x, yy, tok_w, tok_h, color="violet", r=0.03, lw=1.0)
    cv.text(tok_x + tok_w / 2, y0 - 0.72, r"$\vdots$", size=13)
    cls_y = y0 - 1.12
    cv.box(tok_x, cls_y, tok_w, tok_h, color="yellow", r=0.03, lw=1.0)
    cv.text(tok_x + tok_w / 2, y0 + 1.32, r"$82\times64$", size=11)
    cv.text(tok_x + tok_w + 0.08, cls_y + tok_h / 2, "CLS", size=10.5, ha="left", color=PAL["yellow"][2], weight="bold")
    cv.arrow([(2.1, y0 - 1.375), (tok_x + tok_w / 2, y0 - 1.375), (tok_x + tok_w / 2, cls_y)],
             color=PAL["yellow"][2], lw=1.15, scale=8)

    # Pre-LN transformer block (x2, CV-RL vertical wiring with zero dangling lines).
    cx0, cw = 5.15, 2.4
    cv.container(cx0, y0 - 1.82, cw, 3.65, color="violet", title=r"$\times 2$")
    bx, bw = cx0 + 0.42, 1.56
    mid = bx + bw / 2
    rows = [
        ("LayerNorm", "blue", y0 - 1.42),
        ("Multi-head attention", "violet", y0 - 0.8),
        ("LayerNorm", "blue", y0 + 0.12),
        ("FFN", "yellow", y0 + 0.74),
    ]
    for lab, col, yy in rows:
        cv.box(bx, yy, bw, 0.38, lab, color=col, size=10.2, r=0.07)
    cv.op(mid, y0 - 0.16)
    cv.op(mid, y0 + 1.42)
    # Input enters bottom of LayerNorm and splits to first residual skip.
    in_y = y0 - 1.62
    cv.arrow([(tok_x + tok_w + 0.08, y0 + 0.08), (4.85, y0 + 0.08), (4.85, in_y), (mid, in_y), (mid, y0 - 1.42)],
             scale=8, lw=1.1)
    cv.arrow([(bx - 0.18, in_y), (bx - 0.18, y0 - 0.16), (mid - 0.11, y0 - 0.16)], scale=8, lw=1.05)
    for ya, yb in ((y0 - 1.04, y0 - 0.8), (y0 - 0.42, y0 - 0.27), (y0 - 0.05, y0 + 0.12),
                   (y0 + 0.5, y0 + 0.74), (y0 + 1.12, y0 + 1.31)):
        cv.arrow([(mid, ya), (mid, yb)], scale=8, lw=1.05)
    # Second residual skip on right side of block.
    cv.arrow([(mid, y0 + 0.02), (bx + bw + 0.18, y0 + 0.02), (bx + bw + 0.18, y0 + 1.42),
              (mid + 0.11, y0 + 1.42)], scale=8, lw=1.05)
    # Output exits top op cleanly out the right side to attention heads.
    cv.arrow([(mid, y0 + 1.53), (mid, y0 + 1.68), (cx0 + cw + 0.22, y0 + 1.68),
              (cx0 + cw + 0.22, y0), (8.12, y0)], scale=10, lw=1.2)

    # Real CLS -> spatial cell attention maps (last layer, 4 heads).
    att = d["m4/attention"][t, -1]
    hx, hy, hs = 8.2, y0 - 1.42, 1.2
    for h in range(4):
        cx = hx + (h % 2) * (hs + 0.16)
        cy = hy + (1 - h // 2) * (hs + 0.3)
        cv.image(overlay(crop, att[h], "violet", strength=0.88, gamma=0.72), cx, cy, hs, hs, interpolation="nearest")
        cv.text(cx + hs / 2, cy + hs + 0.13, f"head {h + 1}", size=10.5, color=MUTED)
    cv.text(hx + hs + 0.08, hy - 0.38,
            r"$\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$", size=14.5, color=PAL["violet"][2])

    cv.arrow([(hx + 2 * hs + 0.26, y0), (11.15, y0)])
    cv.box(11.2, y0 - 0.56, 1.38, 1.12, "CLS · max\nmean · centre", color="violet", size=10.5)
    cv.arrow([(12.63, y0), (12.98, y0)])
    cv.mlp(13.08, y0, [4, 4], 0.55, 0.82, color="violet")
    cv.arrow([(13.72, y0), (14.05, y0)])
    cv.bars(d["m4/probs"][t], 14.1, y0 - 0.45, 1.45, 0.9, ACTION_COLORS)
    cv.text(14.82, y0 - 0.78, r"$\pi_\theta(a\mid o_t)$", size=13)

    # Recurrent PPO (shared CoordSpatial encoder + separate Actor & Critic LSTMs).
    cv.title(0.45, 4.62, "Recurrent PPO · Actor & Critic LSTM", color="blue", size=13.5, ha="left")
    mem = d["m8/memory"]
    crops = d["m8/crops"]
    steps = [12, 15, 18, 21]
    xs = [0.65 + k * 2.0 for k in range(4)]
    y_img, y_enc, y_act, y_cri = 3.12, 2.38, 1.42, 0.52
    for k, (s, x) in enumerate(zip(steps, xs)):
        cv.image(crops[s], x, y_img, 1.05, 1.05)
        cv.text(x + 0.525, y_img + 1.2, rf"$o_{{t{s - steps[-1]:+d}}}$" if s != steps[-1] else r"$o_t$", size=12.5)
        cv.arrow([(x + 0.525, y_img), (x + 0.525, y_enc + 0.18)], lw=1.1, scale=8)
        cv.arrow([(x + 0.525, y_enc - 0.18), (x + 0.525, y_act + 0.25)], lw=1.1, scale=8)
        # Branch to critic LSTM cleanly on the left side of the actor cell.
        cv.arrow([(x + 0.525, y_enc - 0.18), (x - 0.04, y_enc - 0.34), (x - 0.04, y_cri), (x + 0.06, y_cri)],
                 lw=0.95, color=PAL["green"][2], scale=7)
        cv.box(x + 0.06, y_act - 0.25, 0.93, 0.5, "Actor\nLSTM", color="yellow", size=9.8, r=0.07)
        cv.box(x + 0.06, y_cri - 0.25, 0.93, 0.5, "Critic\nLSTM", color="green", size=9.8, r=0.07)
        if k:
            cv.arrow([(xs[k - 1] + 0.99, y_act), (x + 0.06, y_act)], color=PAL["yellow"][2], lw=1.2, scale=8)
            cv.text((xs[k - 1] + 0.99 + x + 0.06) / 2, y_act + 0.18, r"$(h,c)$", size=10, color=PAL["yellow"][2])
            cv.arrow([(xs[k - 1] + 0.99, y_cri), (x + 0.06, y_cri)], color=PAL["green"][2], lw=1.2, scale=8)
    cv.box(0.65, y_enc - 0.18, xs[-1] + 1.05 - 0.65, 0.36, "shared CoordSpatial encoder", color="blue", size=11)
    cv.arrow([(xs[-1] + 0.99, y_act), (xs[-1] + 1.5, y_act)], lw=1.2)
    cv.text(xs[-1] + 1.82, y_act, r"$\pi_\theta$", size=15.5)
    cv.arrow([(xs[-1] + 0.99, y_cri), (xs[-1] + 1.5, y_cri)], lw=1.2)
    cv.text(xs[-1] + 1.82, y_cri, r"$V_\phi$", size=15.5)

    # Real 128-unit actor LSTM memory heatmap across the Level 9 episode.
    ax = cv.axes(9.75, 0.72, 5.45, 3.15, size=10.5)
    order = np.argsort(np.argmax(np.abs(mem), axis=0))
    im = ax.imshow(mem[:, order].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    slice_labels = [r"$t{-}9$", r"$t{-}6$", r"$t{-}3$", r"$t$"]
    for s, sl in zip(steps, slice_labels):
        ax.axvline(s, color=INK, lw=1.0, ls=(0, (3, 2)))
        ax.text(s, -5, sl, ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xlabel("step $t$", fontsize=11.5)
    ax.set_ylabel(r"$h_t$ unit (sorted by peak)", fontsize=11)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 64, 127])
    ax.text(0.5, 1.13, "actor hidden state over Level 9 episode", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=11.5, weight="bold", color=PAL["violet"][2])
    ax.text(len(mem) - 1, -17, "× death", color=RED, ha="right", va="bottom", fontsize=9.5, weight="bold")
    cax = cv.fig.add_axes([15.35 / cv.w, 0.72 / cv.h, 0.18 / cv.w, 3.15 / cv.h])
    cb = cv.fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=9.5)
    cb.outline.set_linewidth(1.0)
    return "arch02_relational_mhsa_and_lstm", cv


# ─────────────────────────────────────────────────────────────────────────────
def fig_simba(d):
    cv = Canvas(16.4, 6.7)

    # SimBa (exact SimBaCoordExtractor: x2 residual blocks + final LayerNorm outside).
    cx = 1.95
    cv.title(cx, 6.32, "SimBa", color="yellow", size=13.5)
    cv.text(cx, 0.35, r"$z=\mathrm{CoordSpatial}(o_t)\in\mathbb{R}^{256}$", size=11)
    cv.container(0.45, 1.05, 3.0, 3.7, color="yellow", title=r"$\times 2$")
    cv.box(cx - 0.92, 1.4, 1.84, 0.42, "LayerNorm", color="blue", size=10.5)
    cv.box(cx - 0.92, 2.2, 1.84, 0.42, "Linear + ReLU", color="yellow", size=10.5)
    cv.box(cx - 0.92, 3.0, 1.84, 0.42, "Linear", color="yellow", size=10.5)
    cv.op(cx, 4.1)
    # Final LayerNorm + readout outside x2 loop.
    cv.box(cx - 0.92, 5.15, 1.84, 0.42, "LayerNorm · out", color="blue", size=10.5)
    cv.arrow([(cx, 0.62), (cx, 1.4)], scale=8, lw=1.1)
    cv.arrow([(cx, 1.18), (cx - 1.22, 1.18), (cx - 1.22, 4.1), (cx - 0.11, 4.1)], scale=8, lw=1.1)
    for ya, yb in ((1.82, 2.2), (2.62, 3.0), (3.42, 3.99), (4.21, 5.15), (5.57, 5.95)):
        cv.arrow([(cx, ya), (cx, yb)], scale=8, lw=1.1)
    cv.text(cx + 0.25, 5.8, r"$\mathbb{R}^{128}$", size=11, ha="left", color=MUTED)

    # b · SimBaV2 (exact SimBaV2CoordExtractor: embed outside, x3 hyperspherical LERP blocks, out proj outside).
    cx = 6.15
    cv.title(cx, 6.32, "SimBaV2", color="green", size=13.5)
    cv.text(cx, 0.28, r"$z=\mathrm{CoordSpatial}(o_t)\in\mathbb{R}^{256}$", size=11)
    cv.box(cx - 1.0, 0.72, 2.0, 0.4, r"$h_0=\ell_2(W_e z)\in\mathbb{S}^{255}$", color="green", size=10.5)
    cv.container(4.5, 1.42, 3.35, 3.55, color="green", title=r"$\times 3$")
    cv.text(7.72, 4.77, r"$W_{i,:}\!\leftarrow\!\hat W_{i,:}$", size=9.8, ha="right", color=PAL["green"][2])
    cv.box(cx - 0.92, 1.78, 1.84, 0.4, "Scaled Linear + ReLU", color="green", size=9.8)
    cv.box(cx - 0.92, 2.52, 1.84, 0.4, r"Linear + $\ell_2$ norm", color="green", size=10.2)
    cv.op(cx, 3.45)
    cv.text(cx + 0.2, 3.45, r"$(1-\alpha)h+\alpha\tilde h$", size=10.2, ha="left", color=PAL["green"][2])
    cv.box(cx - 0.92, 4.02, 1.84, 0.4, r"$\ell_2$ norm ($\mathbb{S}^{255}$)", color="green", size=10.2)
    cv.box(cx - 1.0, 5.25, 2.0, 0.4, r"$\ell_2(W_o h)\cdot s_o$", color="teal", size=10.5)
    cv.arrow([(cx, 0.52), (cx, 0.72)], scale=8, lw=1.1)
    cv.arrow([(cx, 1.12), (cx, 1.78)], scale=8, lw=1.1)
    cv.arrow([(cx, 1.56), (cx - 1.32, 1.56), (cx - 1.32, 3.45), (cx - 0.11, 3.45)], scale=8, lw=1.1)
    for ya, yb in ((2.18, 2.52), (2.92, 3.34), (3.56, 4.02), (4.42, 5.25), (5.65, 6.0)):
        cv.arrow([(cx, ya), (cx, yb)], scale=8, lw=1.1)
    cv.text(cx + 0.25, 5.86, r"$\mathbb{R}^{128}$", size=11, ha="left", color=MUTED)

    # c · Real feature L2 norms across blocks on Level 9 (no M5/M15 tags).
    ax = cv.axes(9.2, 1.05, 3.0, 4.75, size=11)
    n5, n15 = d["m5/norms"], d["m15/norms"]
    ax.axhline(1.0, color=PAL["green"][1], lw=1.2, ls=(0, (4, 3)), alpha=0.65, zorder=1)
    for norms, col, lab in ((n5, PAL["yellow"][1], "SimBa"), (n15, PAL["green"][1], "SimBaV2")):
        xs = np.arange(norms.shape[1])
        ax.errorbar(xs, norms.mean(0), yerr=norms.std(0), color=col, lw=2.5, marker="o", ms=7.5,
                    markeredgecolor=INK, markeredgewidth=0.9, capsize=4, label=lab, zorder=3)
    ax.text(2.95, 1.85, r"$\Vert h\Vert_2 = 1$", fontsize=10, color=PAL["green"][2], ha="right")
    ax.set_xticks(range(4), ["input", "1", "2", "3"])
    ax.set_xlabel("residual block", fontsize=12)
    ax.set_ylabel(r"$\Vert h\Vert_2$ on Level 9", fontsize=12)
    ax.set_ylim(-0.5, 29.5)
    ax.legend(frameon=False, fontsize=11.5, loc="upper left")

    # d · Real SimBaV2 trajectory on the unit hypersphere S^255 (geodesic arcs).
    lat = d["m15/latent"]
    z = lat - lat.mean(0)
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    p = lat @ vt[:3].T
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    cx, cy, r = 14.35, 3.65, 1.8
    cv.sphere(cx, cy, r, color="green")
    colors = cmap("blue")(np.linspace(0.28, 1.0, len(p)))
    for i in range(len(p) - 1):
        # Great-circle interpolation on S^2 between consecutive episode states.
        s = np.linspace(0, 1, 14)[:, None]
        arc = (1 - s) * p[i] + s * p[i + 1]
        arc /= np.linalg.norm(arc, axis=1, keepdims=True)
        front_seg = arc[:, 2].mean() >= 0
        cv.ax.plot(cx + r * arc[:, 0], cy + r * arc[:, 1], color=colors[i],
                   lw=1.35 if front_seg else 0.8, alpha=0.85 if front_seg else 0.35,
                   ls="-" if front_seg else (0, (2, 2)), zorder=4 if front_seg else 2.5)
    front = p[:, 2] >= 0
    cv.ax.scatter(cx + r * p[~front, 0], cy + r * p[~front, 1], c=colors[~front], s=18,
                  alpha=0.45, edgecolors=INK, linewidths=0.4, zorder=3)
    cv.ax.scatter(cx + r * p[front, 0], cy + r * p[front, 1], c=colors[front], s=38,
                  edgecolors=INK, linewidths=0.65, zorder=5)
    cv.ax.scatter([cx + r * p[0, 0]], [cy + r * p[0, 1]], s=62, c="white",
                  edgecolors=PAL["blue"][2], linewidths=1.8, zorder=6)
    cv.ax.scatter([cx + r * p[-1, 0]], [cy + r * p[-1, 1]], marker="*", s=240, c=PAL["yellow"][1],
                  edgecolors=INK, linewidths=0.9, zorder=7)
    cv.text(cx, 1.48, r"$h_t\in\mathbb{S}^{255}$, Level 9 episode", size=11.5, color=PAL["green"][2])
    # Compact step-gradient legend strip below sphere.
    cv.strip(np.linspace(0, 1, 33), cx - 1.05, 0.92, 2.1, 0.14, "blue")
    cv.text(cx - 1.05, 0.7, r"$t=0$ (start)", size=9.8, ha="left", color=MUTED)
    cv.text(cx + 0.88, 0.7, r"$t=32$ (win)", size=9.8, ha="right", color=MUTED)
    cv.ax.scatter([cx + 1.0], [0.7], marker="*", s=75, c=PAL["yellow"][1],
                  edgecolors=INK, linewidths=0.65, zorder=6)
    return "arch03_simba_vs_simbav2", cv


# ─────────────────────────────────────────────────────────────────────────────
def fig_drc(d):
    cv = Canvas(16.4, 9.1)

    # DRC iterative convolutional planning (real Level 9 step t=17: agent by Enemy, Door, Trap).
    cv.title(0.4, 8.82, "Iterative convolutional planning (T = 5 ticks)", color="green", size=13.5, ha="left")
    t = 17
    vis, crop = d["m14/visual"][t], d["m14/crops"][t]
    y = 6.55
    imgs, edges = cards(vis, crop, n=3, frames=4)
    cv.stack(imgs, 0.4, y - 0.78, 1.4, dx=0.065, dy=0.052, edges=edges)
    cv.text(1.25, y - 1.1, r"$64\times9\times9$", size=12)
    cv.strip(d["m14/vector"][t][:20], 0.4, y - 1.82, 1.65, 0.14, "gray")
    cv.text(1.22, y - 2.08, r"$\mathbf{v}\in\mathbb{R}^{60}$", size=11)

    cv.arrow([(2.28, y), (2.56, y)])
    cv.trapezoid(2.6, y, 0.85, 1.0, 0.68, "Coord\nConv", color="blue", size=10.2)
    ticks = d["m14/ticks"][t]
    vmax = float(ticks.max())
    tx, ts, gap = 3.85, 1.06, 0.52
    cv.arrow([(3.5, y), (tx, y)])
    for k in range(6):
        x = tx + k * (ts + gap)
        # Consistent shared scale with gentle gamma=0.58 shows BOTH focusing and amplitude growth.
        cv.image(overlay(crop, ticks[k], "blue", strength=0.86, vmax=vmax, gamma=0.58),
                 x, y - ts / 2, ts, ts, interpolation="nearest")
        cv.text(x + ts / 2, y - ts / 2 - 0.22, rf"$s_{k}$", size=13.5)
        cv.text(x + ts / 2, y - ts / 2 - 0.46, f"max {ticks[k].max():.1f}", size=9.2, color=MUTED)
        if k < 5:
            cv.circle(x + ts + gap / 2, y, 0.18, r"$F_\theta$", color="green", size=10.5)
            cv.arrow([(x + ts, y), (x + ts + gap / 2 - 0.18, y)], scale=8, lw=1.05)
            cv.arrow([(x + ts + gap / 2 + 0.18, y), (x + ts + gap, y)], scale=8, lw=1.05)

    top = y + ts / 2 + 0.45
    cv.arrow([(3.02, y + 0.48), (3.02, top), (tx + 4 * (ts + gap) + ts + gap / 2, top)], head=False,
             color=PAL["green"][2], dashed=True, lw=1.2)
    for k in range(5):
        xc = tx + k * (ts + gap) + ts + gap / 2
        cv.arrow([(xc, top), (xc, y + 0.18)], color=PAL["green"][2], dashed=True, lw=1.2, scale=9)
    cv.text(3.15, top + 0.2, r"input injection $x_0$ (shared cell $F_\theta$)", size=11, color=PAL["green"][2], ha="left")
    cv.text(tx + 2.8 * (ts + gap), y - 1.32,
            r"$s_{i+1}=s_i+\sigma\!\left(G_\theta[s_i,x_0]\right)\odot C_\theta[s_i,x_0]$",
            size=14.5, color=PAL["green"][2])

    endx = tx + 6 * (ts + gap) - gap
    cv.arrow([(endx, y), (endx + 0.28, y)], scale=9)
    cv.box(endx + 0.32, y - 0.38, 1.02, 0.76, "Readout\n+ MLP", color="blue", size=10)
    # Vector joins Readout cleanly below the planning formula.
    cv.arrow([(2.05, y - 1.75), (endx + 0.83, y - 1.75), (endx + 0.83, y - 0.38)],
             color=MUTED, lw=1.05, scale=8)
    cv.arrow([(endx + 1.34, y), (endx + 1.62, y)], scale=9)
    probs = softmax(d["m14/policy_logits"][t])
    cv.bars(probs, endx + 1.66, y - 0.42, 1.25, 0.86, ACTION_COLORS)
    cv.text(endx + 2.28, y - 0.74, r"$\pi_\theta(a\mid o_t)$", size=12.5)

    # Recurrent DRC-GRU across steps (faithful vertical DRC -> GRU wiring + floor-separated PCA).
    cv.title(0.4, 4.28, "Recurrent DRC-GRU across steps", color="yellow", size=13.5, ha="left")
    mem = d["m17/memory"]
    crops = d["m17/crops"]
    floors = d["m17/positions"][:, 2]
    seq_t = [10, 11, 12]
    xs = [0.75 + k * 2.1 for k in range(3)]
    y_obs, y_drc, y_gru = 2.75, 1.98, 1.02
    for k, (st, x) in enumerate(zip(seq_t, xs)):
        im_cards, ed = cards(d["m17/visual"][st], crops[st], n=2, frames=2)
        cv.stack(im_cards, x, y_obs, 0.96, dx=0.055, dy=0.045, edges=ed, lw=0.8)
        cv.text(x + 0.56, y_obs + 1.24, rf"$o_{{t{k - 2:+d}}}$" if k < 2 else r"$o_t$", size=12)
        cv.arrow([(x + 0.48, y_obs), (x + 0.48, y_drc + 0.22)], lw=1.1, scale=8)
        cv.arrow([(x + 0.48, y_drc - 0.22), (x + 0.48, y_gru + 0.3)], lw=1.1, scale=8)
        cv.text(x + 0.68, (y_drc - 0.22 + y_gru + 0.3) / 2,
                rf"$z_{{t{k - 2:+d}}}$" if k < 2 else r"$z_t$", size=11, ha="left", color=PAL["blue"][2])
        cv.box(x + 0.03, y_gru - 0.3, 0.9, 0.6, "GRU", color="yellow", size=12)
        if k:
            cv.arrow([(xs[k - 1] + 0.93, y_gru), (x + 0.03, y_gru)], color=PAL["yellow"][2], lw=1.25, scale=9)
            cv.text((xs[k - 1] + 0.93 + x + 0.03) / 2, y_gru + 0.19, r"$h$", size=11.5, color=PAL["yellow"][2])
    cv.box(0.75, y_drc - 0.22, xs[-1] + 0.96 - 0.75, 0.44, "shared DRC encoder (32×9×9)", color="blue", size=11)
    cv.arrow([(xs[-1] + 0.93, y_gru), (xs[-1] + 1.5, y_gru)], lw=1.2)
    cv.text(xs[-1] + 1.85, y_gru + 0.18, r"$\pi_\theta$", size=15)
    cv.text(xs[-1] + 1.85, y_gru - 0.22, r"$p_\phi$", size=15)
    cv.text(3.35, 0.35, r"separate Actor & Critic GRU · $h \leftarrow (1-d)\,h$ · BPTT 32 steps",
            size=10.8, color=MUTED)

    # Real GRU hidden state PCA coloured by floor (shows latent separation of F2, F1, F0).
    z = mem - mem.mean(0)
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    p = z @ vt[:2].T
    ax = cv.axes(8.75, 0.58, 3.65, 3.15, size=10.5)
    ax.plot(p[:, 0], p[:, 1], color="#B0B0B0", lw=1.2, zorder=1)
    floor_style = [(2, PAL["blue"][1], "Floor 2"), (1, PAL["green"][1], "Floor 1"), (0, PAL["pink"][1], "Floor 0")]
    for fl_id, col, lab in floor_style:
        m = floors == fl_id
        ax.scatter(p[m, 0], p[m, 1], c=col, s=36, edgecolors=INK, linewidths=0.6, label=lab, zorder=3)
    picks = [0, 12, 23, len(p) - 1]
    pick_colors = ["blue", "green", "pink", "pink"]
    offsets = [(0.55, -0.55), (-0.75, 0.45), (0.6, 0.5), (0.65, -0.45)]
    for k, (s, bcol, (dx, dy)) in enumerate(zip(picks, pick_colors, offsets)):
        ax.annotate(
            str(k + 1), xy=(p[s, 0], p[s, 1]), xytext=(p[s, 0] + dx, p[s, 1] + dy),
            fontsize=9.5, weight="bold", color=INK, ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.22", facecolor="white", edgecolor=PAL[bcol][1], lw=1.4),
            arrowprops=dict(arrowstyle="-", color=PAL[bcol][1], lw=1.0), zorder=6,
        )
    ax.legend(frameon=False, fontsize=9.5, loc="lower left", handletextpad=0.3)
    ax.set_xlabel("PC 1 of $h_t$", fontsize=11.5)
    ax.set_ylabel("PC 2", fontsize=11.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("GRU memory separates the 3 floors", fontsize=11, weight="bold", color=PAL["yellow"][2])

    for k, (s, bcol) in enumerate(zip(picks, pick_colors)):
        x = 12.95 + (k % 2) * 1.62
        yy = 2.22 - (k // 2) * 1.65
        cv.image(crops[s], x, yy, 1.42, 1.42)
        cv.badge(x + 0.2, yy + 1.22, str(k + 1), color=bcol, r=0.14, size=10)
    return "arch04_drc_planning_and_gru", cv


# ─────────────────────────────────────────────────────────────────────────────
def fig_spo(d):
    cv = Canvas(16.4, 10.2)
    t = 17

    # Left: Agent container (CV-RL style pink-tinted rounded frame).
    cv.box(0.25, 0.3, 6.75, 9.6, fill="#F9E5E3", edge=RED, lw=1.8, r=0.32, z=0)
    cv.text(0.58, 9.62, "Agent", size=14, weight="bold", ha="left")
    cv.container(0.52, 6.95, 6.2, 2.42, color="gray", title=None)
    cv.text(1.55, 9.17, r"Actor $\pi_\theta$ (DRC, $T=5$)", size=12.5, weight="bold", ha="left", color=INK, zorder=2)
    cv.container(0.52, 3.85, 6.2, 2.42, color="gray", title=None)
    cv.text(1.55, 6.07, r"Critic $p_\phi(z\mid o_t)$ (DRC, $T=5$)", size=12.5, weight="bold", ha="left", color=INK, zorder=2)

    def network(y, color):
        cv.box(0.75, y - 0.28, 0.65, 0.56, r"$o_t$", color="gray", fill="white", size=13.5)
        end = block_chain(cv, 1.62, y, ["Conv", "t1", "t2", "t3", "t4", "t5", "MLP"],
                          ["blue", "green", "green", "green", "green", "green", color],
                          w=0.34, h=1.02, gap=0.11, size=9.8)
        cv.arrow([(1.4, y), (1.62, y)], scale=8, lw=1.05)
        cv.block_arrow(end + 0.06, y, 0.48, height=0.3, color=color)
        return end + 0.6

    # Actor output: real masked action distribution.
    x_out = network(8.0, "yellow")
    probs = softmax(d["m14/policy_logits"][t])
    cv.bars(probs, x_out, 7.58, 1.22, 0.82, ACTION_COLORS)
    cv.text(x_out + 0.61, 7.3, "Mask + Unimix", size=9.8, color=MUTED)

    # Critic output: real 51-bin HL-Gauss symlog return distribution.
    x_out = network(4.92, "green")
    vp = d["m14/value_probs"][t]
    keep = vp > 1e-3
    lo, hi = max(0, int(np.argmax(keep)) - 2), min(len(vp), len(vp) - int(np.argmax(keep[::-1])) + 2)
    cv.bars(vp[lo:hi], x_out, 4.5, 1.22, 0.82, [PAL["green"][1]] * (hi - lo), lw=0.45)
    cv.text(x_out + 0.61, 4.22, "51 symlog bins", size=9.8, color=MUTED)

    # Bottom-left: DRC tick block definition (CV-RL zoom-in).
    cv.container(0.52, 0.55, 6.2, 2.98, color="gray", title="DRC tick block (shared across t1–t5)", title_color=INK)
    cx = 2.05
    cv.text(cx, 0.82, r"$[s_i,\,x_0]$", size=12.5)
    rows = [("3×3 conv (96→48)", "violet", 1.32), ("GroupNorm · ReLU", "teal", 1.92), ("3×3 conv (48→48)", "violet", 2.52)]
    prev = 1.0
    for lab, col, yy in rows:
        cv.box(cx - 0.95, yy - 0.19, 1.9, 0.38, lab, color=col, size=10)
        cv.arrow([(cx, prev), (cx, yy - 0.19)], scale=8, lw=1.0)
        prev = yy + 0.19
    cv.box(3.55, 1.72, 1.2, 0.4, r"1×1 conv, $\sigma$", color="pink", size=10.5)
    cv.arrow([(cx, 1.02), (4.15, 1.02), (4.15, 1.72)], scale=8, lw=1.0)
    cv.circle(5.32, 2.92, 0.13, r"$\odot$", fill="white", size=13, lw=1.1)
    cv.arrow([(cx, 2.71), (cx, 2.92), (5.19, 2.92)], scale=8, lw=1.0)
    cv.arrow([(4.15, 2.12), (4.15, 2.58), (5.32, 2.58), (5.32, 2.79)], scale=8, lw=1.0)
    cv.op(6.1, 2.92)
    cv.arrow([(5.45, 2.92), (5.99, 2.92)], scale=8, lw=1.0)
    cv.arrow([(6.1, 1.0), (6.1, 2.81)], scale=8, lw=1.0)
    cv.arrow([(6.1, 3.03), (6.1, 3.32)], scale=8, lw=1.0)
    cv.text(6.1, 0.82, r"$s_i$", size=12.5)
    cv.text(5.88, 3.24, r"$s_{i+1}$", size=12.5, ha="right")

    # Top-right: Environment (16 maze envs + real Level 9 winning episode floors).
    cv.box(9.2, 7.42, 6.95, 2.48, fill="white", edge=INK, lw=1.5, r=0.22, z=0)
    cv.text(9.45, 9.65, "16 maze envs · Level 9 winning episode", size=12.5, weight="bold", ha="left")
    floors = d["m14/floors"]
    picks = [0, 9, 18, len(floors) - 1]
    for k, s in enumerate(picks):
        x = 9.42 + k * 1.66
        floor_window(cv, floors[s], d["m14/positions"][s], x, 7.78, 1.52)
        lab = rf"$t={s}$ (win)" if k == 3 else rf"$t={s}$"
        cv.text(x + 0.76, 7.58, lab, size=10, color=PAL["green"][2] if k == 3 else MUTED,
                weight="bold" if k == 3 else "normal")

    # Interaction flow: Actor -> Action a_t -> Environment (clean horizontal lane at y=8.0).
    cv.box(7.45, 7.72, 1.32, 0.56, r"Action $a_t$", fill="white", edge=INK, size=11.5, lw=1.4)
    cv.block_arrow(6.75, 8.0, 0.65, height=0.28, color="yellow")
    cv.arrow([(8.77, 8.0), (9.2, 8.0)], color=INK, lw=1.6, scale=11)

    # Observation lane: Environment -> Observation -> corridor y=6.62 between Actor & Critic -> o_t (ZERO CROSSING!).
    cv.box(7.45, 6.34, 1.45, 0.54, r"Observation $o_t$", fill="white", edge=RED, size=11, lw=1.5)
    cv.arrow([(10.18, 7.42), (10.18, 6.61), (8.9, 6.61)], color=RED, lw=1.6, scale=11)
    cv.arrow([(7.45, 6.61), (1.07, 6.61)], head=False, color=RED, lw=1.45)
    cv.arrow([(1.07, 6.61), (1.07, 7.72)], color=RED, lw=1.45, scale=10)
    cv.arrow([(1.07, 6.61), (1.07, 5.2)], color=RED, lw=1.45, scale=10)

    # GAE + SPO actor loss + HL-Gauss critic target (clean lanes below y=6.2).
    cv.box(12.85, 5.12, 2.35, 0.62, r"GAE  $\hat A_t$", color="yellow", size=12.5)
    cv.arrow([(14.02, 7.42), (14.02, 5.74)], color=INK, lw=1.4)
    cv.text(14.2, 6.55, r"$r_t$", size=13, ha="left")
    # Critic value V_phi feeds GAE cleanly at y=5.55 (above SPO loss box).
    cv.arrow([(6.72, 5.45), (12.85, 5.45)], color=PAL["green"][2], lw=1.35, scale=10)
    cv.text(9.8, 5.65, r"$V_\phi(o_t)=\mathbb{E}[\mathrm{symexp}(z)]$", size=11, color=PAL["green"][2])

    # SPO actor loss.
    cv.box(7.85, 3.85, 4.35, 1.15, "", fill="white", edge=INK, lw=1.35)
    cv.text(10.02, 4.76, "SPO actor loss", size=11, color=MUTED, weight="bold")
    cv.text(10.02, 4.26, r"$\rho_t\hat A_t-\frac{|\hat A_t|}{2\epsilon}(\rho_t-1)^2$",
            size=15, color=PAL["pink"][2])
    cv.arrow([(12.85, 5.28), (12.52, 5.28), (12.52, 4.42), (12.2, 4.42)], color=INK, lw=1.3)

    # HL-Gauss critic target -> red gradient directly into Critic.
    cv.box(12.85, 3.65, 2.35, 0.62, "HL-Gauss target", color="green", size=11.5)
    cv.arrow([(14.02, 5.12), (14.02, 4.27)], color=INK, lw=1.3)
    cv.arrow([(12.85, 3.72), (12.55, 3.72), (12.55, 3.48), (7.3, 3.48), (7.3, 4.35), (6.72, 4.35)],
             color=RED, lw=1.55, scale=10)
    cv.text(9.8, 3.62, r"$\nabla_\phi$ (cross-entropy)", size=10.5, color=RED)

    # Bottom-right: ExIt self-imitation with real D4 views + D4-8x TTA inference note.
    cv.box(7.5, 0.3, 8.65, 2.9, fill="#FFF9E0", edge=PAL["yellow"][1], lw=1.5, r=0.22, z=0)
    cv.text(7.78, 2.95, "ExIt self-imitation (off-policy winning buffer)", size=12, weight="bold", ha="left",
            color=PAL["yellow"][2])
    cv.box(7.78, 1.38, 1.42, 0.78, "Shortest\nwins", color="yellow", size=11)
    cv.arrow([(9.2, 1.77), (9.55, 1.77)], scale=9)
    crop = d["m14/crops"][t]
    views = [np.rot90(crop, k) for k in range(4)] + [np.rot90(crop[:, ::-1], k) for k in range(4)]
    for k, v in enumerate(views):
        cv.image(v, 9.6 + (k % 4) * 0.64, 1.82 - (k // 4) * 0.64, 0.56, 0.56, lw=0.7)
    cv.text(10.84, 0.88, r"$g\sim\mathrm{Unif}(D_4)$", size=11.5)
    cv.arrow([(12.22, 1.77), (12.6, 1.77)], scale=9)
    cv.box(12.65, 1.42, 2.48, 0.72, r"$-\log\pi_\theta(g a^\star\mid g o)$", color="pink", size=12)
    cv.box(12.65, 0.52, 3.25, 0.58, r"Inference: $D_4$-8× symmetry ensemble", color="blue", size=10.2, r=0.08)

    # Winning rollouts flow down the right margin into Shortest wins.
    cv.arrow([(15.55, 7.42), (15.55, 2.52), (8.49, 2.52), (8.49, 2.16)], color=MUTED, lw=1.15, scale=9)
    cv.text(15.72, 4.9, "winning rollouts", size=10, color=MUTED, rotation=90)

    # Single unified red actor gradient bus (SPO + ExIt -> Actor) along x=7.18.
    cv.arrow([(13.89, 2.14), (13.89, 2.75), (7.18, 2.75), (7.18, 7.35), (6.72, 7.35)],
             color=RED, lw=1.55, scale=10)
    cv.arrow([(7.85, 4.42), (7.18, 4.42)], head=False, color=RED, lw=1.55)
    cv.text(7.3, 6.0, r"$\nabla_\theta$", size=12, color=RED, ha="left", weight="bold")
    return "arch05_sota_spo_hlgauss_exitsil", cv


# ─────────────────────────────────────────────────────────────────────────────
def fig_pqn(d):
    cv = Canvas(16.4, 7.8)
    t = 3
    maps = d["train/maps"]
    cv.container(0.28, 1.15, 3.92, 5.9, color="blue", title="16 parallel envs (train maps)")
    for k in range(16):
        cv.image(maps[k], 0.52 + (k % 4) * 0.88, 5.72 - (k // 4) * 1.0, 0.8, 0.8, lw=0.8)
        cv.text(0.92 + (k % 4) * 0.88, 5.58 - (k // 4) * 1.0, f"L{d['train/levels'][k]}", size=9, color=MUTED)

    y = 4.65
    cv.block_arrow(4.32, y, 0.52, color="blue")
    vis, crop = d["m16/visual"][t], d["m16/crops"][t]
    imgs, edges = cards(vis, crop, n=3, frames=4)
    cv.stack(imgs, 4.98, y - 0.68, 1.28, dx=0.065, dy=0.05, edges=edges)
    cv.text(5.76, y - 0.98, r"$64\times9\times9$", size=12)
    cv.arrow([(6.55, y), (6.76, y)], scale=10)
    cv.trapezoid(6.8, y, 1.28, 1.3, 0.8, "", color="teal")
    cv.text(7.44, y + 0.14, "Spectral", size=11.5)
    cv.text(7.44, y - 0.15, "DRC (T=5)", size=11)
    cv.text(7.44, y + 0.86, "SN + LayerNorm", size=10, color=PAL["teal"][2])
    cv.arrow([(8.13, y), (8.4, y)], scale=10)
    cv.mlp(8.48, y, [4, 4, 3], 0.64, 0.9, color="teal")

    # Real distributional Q output at t=3, tightly zoomed to active support bins 37..44.
    q = d["m16/q_probs"][t]
    centers = d["m14/value_support"]
    symexp = np.sign(centers) * np.expm1(np.abs(centers))
    lo, hi = 37, 45
    ax = cv.axes(10.22, 3.18, 2.7, 3.15, size=9.5)
    ax.imshow(q[:, lo:hi], aspect="auto", cmap=cmap("violet"), interpolation="nearest")
    qv_idx = q[:, lo:hi] @ np.arange(hi - lo) / np.maximum(q[:, lo:hi].sum(1), 1e-8)
    best = int(np.argmax(d["m16/q_values"][t]))
    ax.scatter(qv_idx, np.arange(10), s=22, c="white", edgecolors=INK, linewidths=0.85, zorder=3)
    ax.scatter([qv_idx[best]], [best], s=85, marker="*", c=PAL["yellow"][1], edgecolors=INK, linewidths=0.75, zorder=4)
    ax.set_yticks(range(10), ACTION_LABELS, fontsize=9.2)
    ax.set_xticks([0, 2, 4, 6, 7], [f"{symexp[lo + k]:.0f}" for k in (0, 2, 4, 6, 7)], fontsize=9)
    ax.set_xlabel("return support (symlog bins)", fontsize=10.5)
    cv.arrow([(9.22, y), (9.62, y)], scale=10)
    cv.text(11.57, 6.56, r"$p_\theta(z\mid o_t,a)$  (10 × 51)", size=13, color=PAL["violet"][2])

    cv.arrow([(12.95, y), (13.38, y)], scale=10)
    cv.box(13.42, y - 0.36, 2.65, 0.72, r"masked $\varepsilon$-greedy", color="yellow", size=12)
    cv.arrow([(14.74, y + 0.36), (14.74, 7.35), (2.24, 7.35), (2.24, 7.05)], lw=1.45)
    cv.text(8.5, 7.52, r"actions $a_t$ for all 16 environments", size=12)

    # Boltzmann softmax policy pi_tau feeds Munchausen reward cleanly from the right of p_theta.
    cv.arrow([(12.94, 3.62), (14.34, 3.62), (14.34, 2.25)],
             color=PAL["violet"][2], dashed=True, lw=1.25, scale=9)
    cv.text(14.52, 3.02, r"$\pi_\tau=\mathrm{softmax}(Q_\theta/\tau)$", size=10,
            color=PAL["violet"][2], ha="left")

    # Learning loop: Munchausen-shaped lambda-returns + HL-Gauss TD + ExIt-Q.
    cv.box(12.6, 1.32, 3.48, 0.92, "", color="pink")
    cv.text(14.34, 1.98, "Munchausen reward", size=11, weight="bold", color=PAL["pink"][2])
    cv.text(14.34, 1.56, r"$r_t+\alpha\,\mathrm{clip}(\tau\log\pi_\tau(a_t\mid o_t),-1,0)$", size=11.5)
    cv.arrow([(4.2, 1.78), (12.6, 1.78)], color=INK, lw=1.35)
    cv.text(10.1, 1.96, r"$(o_t, a_t, r_t)$ from all envs · no replay buffer", size=10.8, color=MUTED)

    cv.box(8.85, 0.32, 3.35, 0.7, r"HL-Gauss TD on $G_t^{\lambda}$", color="green", size=11.8)
    cv.box(4.85, 0.32, 3.25, 0.7, r"ExIt-Q ($D_4$-8× margin)", color="yellow", size=11.5)
    cv.arrow([(14.34, 1.32), (14.34, 0.67), (12.2, 0.67)], color=RED, lw=1.55)
    cv.arrow([(8.85, 0.67), (8.1, 0.67)], head=False, color=RED, lw=1.55)
    cv.arrow([(8.48, 0.67), (8.48, 3.65), (7.44, 3.65), (7.44, y - 0.65)], color=RED, lw=1.55, scale=10)
    cv.text(8.62, 2.95, r"$\nabla_\theta$", size=12, color=RED, ha="left", weight="bold")
    return "arch06_sota_pqn_btr_pipeline", cv


# ─────────────────────────────────────────────────────────────────────────────
CURRICULA = {
    "Sequential": ("blue", [0, 0, 0, 0, 1, 0, 0, 0, 0]),
    "Mixed": ("blue", [1] * 9),
    "ALP-GMM": ("violet", [0.2, 0.3, 0.5, 0.8, 1.0, 0.6, 0.3, 0.2, 0.1]),
    "Rehearsal": ("green", [0.15, 0.2, 0.25, 0.3, 0.35, 1.0, 0, 0, 0]),
    "PLR": ("yellow", [0.3, 0.5, 0.2, 0.9, 0.4, 0.7, 0.25, 0, 0]),
    "ZPD-FullReach": ("pink", [0.1, 0.12, 0.15, 0.2, 0.3, 0.55, 1.0, 0.2, 0.1]),
}


def fig_bc(d):
    cv = Canvas(16.4, 7.9)

    # BFS solver demonstration on a real Level 9 train map -> D4 demos -> BC -> MaskablePPO -> Eval.
    floor = d["demo/floor"]
    path = d["demo/path"]
    fx, fy, fs = 0.45, 3.35, 3.9
    cv.image(floor, fx, fy, fs, fs)
    n = floor.shape[0] / 48
    cell = fs / n
    run = [0]
    for k in range(1, len(path)):
        if path[k, 2] != path[0, 2]:
            break
        run.append(k)
    pts = path[run]
    px = fx + (pts[:, 0] + 0.5) * cell
    py = fy + (n - pts[:, 1] - 0.5) * cell
    cv.ax.plot(px[:-1], py[:-1], color=PAL["green"][2], lw=3.2, alpha=0.92, zorder=7, solid_capstyle="round")
    cv.ax.scatter([px[0]], [py[0]], s=85, c="white", edgecolors=PAL["green"][2], linewidths=2.2, zorder=8)
    # Directional arrowhead stopping right at the edge of the SD tile so "SD" stays legible.
    dx, dy = px[-1] - px[-2], py[-1] - py[-2]
    cv.arrow([(px[-2], py[-2]), (px[-2] + 0.62 * dx, py[-2] + 0.62 * dy)],
             color=PAL["green"][2], lw=2.8, scale=14, z=9)
    cv.text(fx + fs / 2, fy - 0.28, "BFS solver route on a Level 9 train map", size=11.5, color=MUTED)

    cv.block_arrow(4.52, 5.3, 0.58, color="green")
    thumbs = [np.rot90(floor, k) for k in range(4)] + [np.rot90(floor[:, ::-1], k) for k in range(4)]
    for k, img in enumerate(thumbs):
        cv.image(img, 5.28 + (k % 4) * 0.62, 5.45 - (k // 4) * 0.62, 0.55, 0.55, lw=0.7)
    cv.text(6.48, 4.18, r"$D_4\times 8$ demos", size=12)
    cv.text(6.48, 3.88, r"$(o_t, a_t^\star, m_t)$", size=11, color=MUTED)
    cv.arrow([(7.8, 5.3), (8.2, 5.3)])

    cv.box(8.25, 4.72, 2.38, 1.16, "", color="green")
    cv.text(9.44, 5.56, "Behaviour cloning", size=12, weight="bold", color=PAL["green"][2])
    cv.text(9.44, 5.06, r"$-\log\pi_\theta(a^\star\mid o, m)$", size=13)
    cv.arrow([(10.63, 5.3), (11.3, 5.3)], lw=1.7)
    cv.text(10.96, 5.54, "init", size=11, color=MUTED)

    cv.box(11.35, 4.72, 2.25, 1.16, "", color="yellow")
    cv.text(12.48, 5.56, "MaskablePPO", size=12, weight="bold", color=PAL["yellow"][2])
    cv.text(12.48, 5.08, "train rollouts", size=11.5)
    curve_path(cv.ax, [(13.1, 5.88), (12.48, 6.95), (11.86, 5.88)], color=RED)
    cv.text(12.48, 6.68, r"$\hat A_t$ (RL fine-tune)", size=11.5, color=RED)

    cv.arrow([(13.6, 5.3), (14.12, 5.3)])
    cv.text(13.86, 5.54, r"$\pi_\theta$", size=12.5)
    cv.box(14.18, 4.45, 1.85, 1.7, "", color="gray", fill="white")
    cv.text(15.1, 5.84, "Evaluation", size=12, weight="bold")
    for k, s in enumerate(("validation", "test", "unseen / OOD")):
        cv.text(15.1, 5.4 - k * 0.32, s, size=11, color=MUTED)

    # Curriculum samplers as level distributions (schematic).
    cv.title(0.45, 2.75, "Curriculum sampling across difficulty levels", color="blue", size=12.5, ha="left")
    cv.text(0.32, 1.4, "weight", size=10.5, color=MUTED, rotation=90)
    names = list(CURRICULA)
    for k, name in enumerate(names):
        color, w = CURRICULA[name]
        x = 0.72 + k * 2.58
        cv.text(x + 1.0, 2.38, name, size=12, weight="bold", color=PAL[color][2])
        w = np.asarray(w, dtype=float)
        hi = w == w.max()
        cv.bars(w, x, 0.75, 2.02, 1.25, [PAL[color][1] if h else "#D0D0D0" for h in hi])
        cv.ax.plot([x, x], [0.75, 2.05], color=INK, lw=1.0, zorder=4)
        cv.text(x + 0.1, 0.5, r"$L_1$", size=10.5, ha="left", color=MUTED)
        cv.text(x + 1.01, 0.5, r"$L_5$", size=10.5, ha="center", color=MUTED)
        cv.text(x + 1.92, 0.5, r"$L_9$", size=10.5, ha="right", color=MUTED)
    return "arch07_bc_rl_and_curricula", cv


FIGURES = [fig_coordspatial, fig_attention_lstm, fig_simba, fig_drc, fig_spo, fig_pqn, fig_bc]


def generate_all(out_dir: Path = OUT_DIR, refresh: bool = False, only=None):
    if refresh:
        arch_samples.collect()
    data = arch_samples.load()
    written = []
    for make in FIGURES:
        if only and not any(o in make.__name__ for o in only):
            continue
        stem, cv = make(data)
        written.append(cv.save(stem, out_dir))
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="replay the checkpoints before drawing")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    for svg, png in generate_all(args.out, args.refresh, args.only):
        print(f"{svg.name} + {png.name}")

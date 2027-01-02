"""Drawing primitives for the architecture figures (figures4papers house style).

Pastel fills with dark outlines, sans-serif text, Computer Modern maths, gradient
block arrows for data flow and red arrows for learning signals.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MPath

INK = "#272727"
MUTED = "#686868"
RED = "#B64342"

# (fill, edge, text) triples from the figures4papers palette.
PAL = {
    "blue": ("#DCE8F5", "#3775BA", "#0F4D92"),
    "green": ("#DDF3DE", "#5FA862", "#2E6B30"),
    "yellow": ("#FFF6CC", "#C9A227", "#7A5C00"),
    "pink": ("#F6CFCB", "#B64342", "#8C2B2A"),
    "violet": ("#EBDDF0", "#9A4D8E", "#5E2A57"),
    "gray": ("#EFEFEF", "#767676", "#272727"),
    "teal": ("#D7EEF0", "#42949E", "#1F5F66"),
}

plt.rcParams.update({
    "font.family": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "cm",
    "svg.fonttype": "none",
    "font.size": 12,
})


def cmap(name: str) -> LinearSegmentedColormap:
    fill, edge, dark = PAL[name]
    return LinearSegmentedColormap.from_list(name, ["#FFFFFF", fill, edge, dark])


def grid_image(rgb: np.ndarray, px: int = 14, line: str = "#C8C8C8") -> np.ndarray:
    """Upsample an (H, W, 3) cell image and draw thin cell borders."""
    big = np.kron(rgb, np.ones((px, px, 1)))
    color = np.asarray(to_rgb(line))
    big[::px, :, :] = color
    big[:, ::px, :] = color
    big[-1, :, :] = color
    big[:, -1, :] = color
    return big


def heat_rgb(values: np.ndarray, name: str, walls: np.ndarray | None = None, vmax=None) -> np.ndarray:
    v = values / (vmax if vmax is not None else max(float(values.max()), 1e-8))
    rgb = cmap(name)(np.clip(v, 0, 1))[..., :3]
    if walls is not None:
        rgb = rgb * (1 - 0.55 * walls[..., None]) + np.asarray(to_rgb(INK)) * 0.55 * walls[..., None]
    return rgb


def plane_rgb(plane: np.ndarray, color: str, bg: str = "#F7F9FB") -> np.ndarray:
    rgb = np.broadcast_to(np.asarray(to_rgb(bg)), plane.shape + (3,)).copy()
    rgb[plane > 0] = to_rgb(color)
    return rgb


def overlay(
    crop: np.ndarray,
    values: np.ndarray,
    name: str,
    strength: float = 0.82,
    vmax: float | None = None,
    gamma: float = 1.0,
) -> np.ndarray:
    """Blend a 9x9 activation map over the rendered 9x9 view."""
    img = crop.astype(float) / 255.0
    side = img.shape[0] // values.shape[0]
    scale = vmax if vmax is not None else max(float(values.max()), 1e-8)
    v = np.clip(values / max(scale, 1e-8), 0.0, 1.0) ** gamma
    up = np.kron(v, np.ones((side, side)))
    color = cmap(name)(up)[..., :3]
    a = strength * up[..., None]
    gray = img.mean(-1, keepdims=True) * 0.55 + 0.45
    return np.clip(gray * (1 - a) + color * a, 0.0, 1.0)


class Canvas:
    """A figure whose data coordinates are inches."""

    def __init__(self, width: float, height: float):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width, height))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")

    # ── text ─────────────────────────────────────────────────────────
    def text(self, x, y, s, size=12, color=INK, ha="center", va="center", weight="normal", style="normal", **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight=weight, style=style, **kw)

    def panel(self, x, y, letter):
        self.text(x, y, letter, size=22, weight="bold", ha="left", va="top")

    def title(self, x, y, s, color="blue", size=13, ha="center"):
        self.text(x, y, s, size=size, weight="bold", color=PAL[color][2], ha=ha)

    # ── shapes ───────────────────────────────────────────────────────
    def box(self, x, y, w, h, label="", color="blue", size=12, r=0.1, lw=1.4, edge=INK,
            dashed=False, fill=None, weight="normal", text_color=INK, z=3):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fill or PAL[color][0], edgecolor=edge, lw=lw,
            ls=(0, (4, 2.5)) if dashed else "-", zorder=z,
        )
        self.ax.add_patch(patch)
        if label:
            self.text(x + w / 2, y + h / 2, label, size=size, weight=weight, color=text_color, zorder=z + 1)
        return patch

    def container(self, x, y, w, h, color="gray", title=None, dashed=True, lw=1.5, title_color=None, fill="white"):
        self.box(x, y, w, h, color=color, fill=fill, edge=PAL[color][1] if color != "gray" else INK,
                 dashed=dashed, lw=lw, r=0.18, z=1)
        if title:
            self.text(x + 0.18, y + h - 0.2, title, size=12.5, weight="bold", ha="left",
                      color=title_color or PAL[color][2], zorder=2)

    def circle(self, x, y, r, label="", color="blue", size=11, lw=1.3, z=4, fill=None, edge=INK, weight="normal"):
        self.ax.add_patch(Circle((x, y), r, facecolor=fill or PAL[color][0], edgecolor=edge, lw=lw, zorder=z))
        if label:
            self.text(x, y, label, size=size, weight=weight, zorder=z + 1)

    def badge(self, x, y, label, color="blue", r=0.13, size=10.5, z=8):
        self.ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=PAL[color][1], lw=1.6, zorder=z))
        self.text(x, y - 0.005, label, size=size, weight="bold", color=INK, zorder=z + 1)

    def op(self, x, y, symbol="+", r=0.11):
        self.ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=INK, lw=1.2, zorder=5))
        d = r * 0.6
        self.ax.plot([x - d, x + d], [y, y], color=INK, lw=1.2, zorder=6)
        if symbol == "+":
            self.ax.plot([x, x], [y - d, y + d], color=INK, lw=1.2, zorder=6)

    def trapezoid(self, x, y, w, h_in, h_out, label="", color="blue", size=13, lw=1.4):
        """Encoder (wide -> narrow) when h_in > h_out, decoder otherwise. (x, y) = left-centre."""
        pts = [(x, y - h_in / 2), (x + w, y - h_out / 2), (x + w, y + h_out / 2), (x, y + h_in / 2)]
        self.ax.add_patch(Polygon(pts, closed=True, facecolor=PAL[color][0], edgecolor=INK, lw=lw, zorder=3))
        if label:
            self.text(x + w / 2, y, label, size=size, zorder=4)

    # ── arrows ───────────────────────────────────────────────────────
    def arrow(self, points, color=INK, lw=1.4, dashed=False, head=True, z=2, scale=12):
        pts = np.asarray(points, dtype=float)
        ls = (0, (4, 2.5)) if dashed else "-"
        if len(pts) > 2:
            self.ax.add_line(Line2D(pts[:-1, 0], pts[:-1, 1], color=color, lw=lw, ls=ls, zorder=z,
                                    solid_capstyle="butt"))
        self.ax.add_patch(FancyArrowPatch(
            tuple(pts[-2]), tuple(pts[-1]), arrowstyle="-|>" if head else "-",
            mutation_scale=scale, color=color, lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0,
        ))

    def block_arrow(self, x, y, length, height=0.36, color="blue", direction="right"):
        """Gradient block arrow (grey -> pastel) pointing right or down from (x, y)."""
        shaft, head = height * 0.5, min(length * 0.45, height * 0.75)
        if direction == "right":
            pts = [(0, -shaft / 2), (length - head, -shaft / 2), (length - head, -height / 2), (length, 0),
                   (length - head, height / 2), (length - head, shaft / 2), (0, shaft / 2)]
            pts = [(x + a, y + b) for a, b in pts]
            extent = (x, x + length, y - height / 2, y + height / 2)
            grad = np.linspace(0, 1, 64)[None, :]
        else:
            pts = [(-shaft / 2, 0), (-shaft / 2, -(length - head)), (-height / 2, -(length - head)), (0, -length),
                   (height / 2, -(length - head)), (shaft / 2, -(length - head)), (shaft / 2, 0)]
            pts = [(x + a, y + b) for a, b in pts]
            extent = (x - height / 2, x + height / 2, y - length, y)
            grad = np.linspace(1, 0, 64)[:, None]
        poly = Polygon(pts, closed=True, facecolor="none", edgecolor=INK, lw=1.1, zorder=4)
        self.ax.add_patch(poly)
        ramp = LinearSegmentedColormap.from_list("ramp", ["#969696", PAL[color][0]])
        im = self.ax.imshow(grad, extent=extent, cmap=ramp, aspect="auto", zorder=3, interpolation="bicubic")
        im.set_clip_path(poly)

    # ── data visuals ─────────────────────────────────────────────────
    def image(self, arr, x, y, w, h, border=INK, lw=1.0, z=3, interpolation="antialiased", alpha=1.0):
        self.ax.imshow(arr, extent=(x, x + w, y, y + h), zorder=z, interpolation=interpolation,
                       aspect="auto", alpha=alpha)
        if border:
            self.ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=border, lw=lw, zorder=z + 0.1))

    def stack(self, images, x, y, size, dx=0.09, dy=0.07, edges=None, lw=0.9):
        """Cards drawn back to front; (x, y) is the bottom-left of the front card."""
        n = len(images)
        for k, img in enumerate(images):
            off = n - 1 - k
            edge = edges[k] if edges is not None else INK
            self.image(img, x + off * dx, y + off * dy, size, size, border=edge, lw=lw,
                       z=3 + k * 0.2, interpolation="nearest")
        return (x, y, size + (n - 1) * dx, size + (n - 1) * dy)

    def vector(self, x, y, w, h, colors, vertical=True, lw=1.2):
        n = len(colors)
        for k, c in enumerate(colors):
            if vertical:
                self.ax.add_patch(Rectangle((x, y + h * k / n), w, h / n, facecolor=c, edgecolor="none", zorder=3))
            else:
                self.ax.add_patch(Rectangle((x + w * k / n, y), w / n, h, facecolor=c, edgecolor="none", zorder=3))
        self.ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=INK, lw=lw, zorder=4))

    def strip(self, values, x, y, w, h, name="blue", vertical=False):
        vals = np.asarray(values, dtype=float)
        rng = vals.max() - vals.min()
        norm = (vals - vals.min()) / (rng if rng > 0 else 1)
        self.vector(x, y, w, h, [cmap(name)(0.15 + 0.85 * v) for v in norm], vertical=vertical)

    def mlp(self, x, y, sizes, width, height, color="violet", r=0.07):
        cols = np.linspace(x, x + width, len(sizes))
        layers = [y + (np.arange(n) - (n - 1) / 2) * (height / max(max(sizes) - 1, 1)) for n in sizes]
        for a in range(len(sizes) - 1):
            for y0 in layers[a]:
                for y1 in layers[a + 1]:
                    self.ax.plot([cols[a], cols[a + 1]], [y0, y1], color=INK, lw=0.55, alpha=0.7, zorder=2)
        for c, ys in zip(cols, layers):
            for yy in ys:
                self.ax.add_patch(Circle((c, yy), r, facecolor=PAL[color][0], edgecolor=INK, lw=0.9, zorder=3))

    def bars(self, values, x, y, w, h, colors, baseline=True, lw=0.8):
        vals = np.asarray(values, dtype=float)
        vals = vals / max(vals.max(), 1e-8)
        n = len(vals)
        bw = w / n
        for k, v in enumerate(vals):
            self.ax.add_patch(Rectangle((x + k * bw + bw * 0.12, y), bw * 0.76, max(v * h, 0.015),
                                        facecolor=colors[k], edgecolor=INK, lw=lw, zorder=3))
        if baseline:
            self.ax.plot([x, x + w], [y, y], color=INK, lw=1.0, zorder=4)

    def sphere(self, cx, cy, r, color="green"):
        """3D-shaded unit sphere with front solid and back dashed meridians."""
        clip = Circle((cx, cy), r, facecolor="none", edgecolor=INK, lw=1.35, zorder=5)
        self.ax.add_patch(clip)
        gx, gy = np.meshgrid(np.linspace(-1, 1, 160), np.linspace(-1, 1, 160))
        dist = np.sqrt((gx + 0.35) ** 2 + (gy - 0.35) ** 2) / 1.85
        ramp = LinearSegmentedColormap.from_list("sph", ["#FFFFFF", PAL[color][0], "#C5E7C6"])
        im = self.ax.imshow(np.clip(dist, 0, 1), extent=(cx - r, cx + r, cy - r, cy + r),
                            cmap=ramp, origin="lower", zorder=1.5, interpolation="bicubic")
        im.set_clip_path(clip)
        t_front = np.linspace(-np.pi, 0, 120)
        t_back = np.linspace(0, np.pi, 120)
        for lat in (-0.48, 0.0, 0.48):
            rr = r * np.sqrt(1 - lat ** 2)
            self.ax.plot(cx + rr * np.cos(t_front), cy + r * lat + 0.24 * rr * np.sin(t_front),
                         color=MUTED, lw=0.75, alpha=0.8, zorder=2)
            self.ax.plot(cx + rr * np.cos(t_back), cy + r * lat + 0.24 * rr * np.sin(t_back),
                         color=MUTED, lw=0.6, ls=(0, (3, 3)), alpha=0.55, zorder=2)
        t_v = np.linspace(-np.pi / 2, np.pi / 2, 120)
        for lon in (-0.55, 0.0, 0.55):
            self.ax.plot(cx + r * lon * np.cos(t_v), cy + r * np.sin(t_v),
                         color=MUTED, lw=0.7, alpha=0.7, zorder=2)

    def axes(self, x, y, w, h, size=11):
        """Inset matplotlib axes in figures4papers style (no top/right spines)."""
        ax = self.fig.add_axes([x / self.w, y / self.h, w / self.w, h / self.h])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(1.4)
        ax.tick_params(labelsize=size, width=1.2)
        return ax

    def save(self, stem, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for ext in ("svg", "png"):
            path = out_dir / f"{stem}.{ext}"
            self.fig.savefig(path, dpi=300, facecolor="white")
            paths.append(path)
        plt.close(self.fig)
        return paths


def curve_path(ax, pts, color=RED, lw=1.5, z=2, scale=13):
    """Smooth quadratic Bezier through three points with an arrowhead."""
    p = MPath(pts, [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3])
    ax.add_patch(FancyArrowPatch(path=p, arrowstyle="-|>", mutation_scale=scale, color=color, lw=lw, zorder=z))


__all__ = [
    "INK", "MUTED", "RED", "PAL", "Canvas", "cmap", "grid_image", "heat_rgb",
    "plane_rgb", "overlay", "curve_path", "PathPatch",
]

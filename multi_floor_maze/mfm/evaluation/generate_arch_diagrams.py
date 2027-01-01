"""Generate 7 hand-crafted PPTX / DeepSeekMath-style vector architecture diagrams.

Renders crisp standalone editable SVG documents and 3x retina PNGs via headless
Google Chrome (--force-device-scale-factor=3) into docs/figures/architectures/.

Design grammar closely follows hand-crafted paper figures (DeepSeekMath PPO/GRPO
& concrete worked-example cards):
- Pure white airy canvas with generous 35-45% breathing room
- Academic Serif typography (Liberation Serif / Nimbus Roman) + italic math symbols
- Compact sculptural rounded boxes (crisp 1.5px charcoal strokes, warm PPTX fills)
- Borderless soft-gray (#F2F3F5) grouping pills & right-side legend cards (NO nested dashed cages)
- Graceful smooth cubic Bezier feedback & skip arcs with crisp operator circles
- Hand-drawn vector Multi-Floor Maze artwork, 3D radial-shaded hypersphere S^{255},
  51-bin Symlog HL-Gauss histograms, and floating colored header-tab worked-example cards
- 100% technically faithful to our PyTorch implementations in mfm/models & mfm/training

Usage:
  python -m mfm.evaluation.generate_arch_diagrams
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[3] / "docs" / "figures" / "architectures"

# Warm PPTX / DeepSeekMath Palette
C = {
    "yellow": "#FFF2CC",     # Trained Models / Policies
    "blue": "#DAE8FC",       # Frozen / EMA / Encoders / Reference
    "green": "#E2F0D9",      # Environment / Ground Truth / Archive / Mask
    "rose": "#F8CECC",       # Critic / Reward / Loss / Bottleneck
    "lavender": "#EFE5F8",   # Attention / Distillation / Soft Policy
    "teal": "#D9EFEF",       # Spectral / Online TD / Hypersphere
    "white": "#FFFFFF",      # Data / Tensors / Ops
    "pill": "#F2F3F5",       # Borderless grouping & legend backdrop
    "card": "#F5F6F8",       # Concrete worked-example card fill
    "stroke": "#3B3B3B",     # Crisp charcoal vector border
    "divider": "#8A8F98",    # Single dashed comparison divider
    "ink": "#1A1A1A",        # Primary text
    "muted": "#555B66",      # Secondary subtle caption
    "red": "#C0392B",        # Gradient / Warning / Firewall
    "orange": "#E67E22",     # Highlight / Match / Emphasis
    "blue_dark": "#24558F",
    "green_dark": "#2E6B38",
    "purple_dark": "#5B3A82",
    "teal_dark": "#1B6B6B",
    # Floating header tab colors (exact worked-example palette)
    "tab_blue": "#7AA6E0",
    "tab_rose": "#E5989B",
    "tab_green": "#8EC07C",
    "tab_amber": "#E6B85C",
    "tab_slate": "#8D99AE",
}

SERIF = "Liberation Serif, Nimbus Roman, DejaVu Serif, Georgia, serif"
SANS = "Liberation Sans, Nimbus Sans, DejaVu Sans, Arial, sans-serif"


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def m_sub(base: str, sub: str, *, italic_base: bool = True, italic_sub: bool = True) -> str:
    """Format an inline SVG math symbol with crisp subscript."""
    b_sty = 'font-style="italic"' if italic_base else 'font-style="normal"'
    s_sty = 'font-style="italic"' if italic_sub else 'font-style="normal"'
    return f'<tspan {b_sty}>{base}</tspan><tspan {s_sty} dy="4" font-size="72%">{sub}</tspan><tspan dy="-4">&#8203;</tspan>'


def m_sup(base: str, sup: str, *, italic_base: bool = True, italic_sup: bool = False) -> str:
    b_sty = 'font-style="italic"' if italic_base else 'font-style="normal"'
    s_sty = 'font-style="italic"' if italic_sup else 'font-style="normal"'
    return f'<tspan {b_sty}>{base}</tspan><tspan {s_sty} dy="-5" font-size="70%">{sup}</tspan><tspan dy="5">&#8203;</tspan>'


def m_subsup(base: str, sub: str, sup: str, *, italic_base: bool = True) -> str:
    b_sty = 'font-style="italic"' if italic_base else 'font-style="normal"'
    return (
        f'<tspan {b_sty}>{base}</tspan>'
        f'<tspan font-style="italic" dy="4" font-size="70%">{sub}</tspan>'
        f'<tspan dy="-9" dx="-5" font-size="68%">{sup}</tspan>'
        f'<tspan dy="5">&#8203;</tspan>'
    )


# =============================================================================
# Reusable Hand-Crafted SVG Builder
# =============================================================================


class SVGCanvas:
    def __init__(self, width: int, height: int):
        self.w = int(width)
        self.h = int(height)
        self.els: list[str] = []

    def add(self, snippet: str):
        self.els.append(snippet)

    def _defs(self) -> str:
        markers = []
        for mid, col in (
            ("arr", C["stroke"]),
            ("arr-red", C["red"]),
            ("arr-blue", C["blue_dark"]),
            ("arr-green", C["green_dark"]),
            ("arr-purple", C["purple_dark"]),
            ("arr-orange", C["orange"]),
            ("arr-teal", C["teal_dark"]),
            ("arr-gray", "#8E96A4"),
        ):
            markers.append(
                f'<marker id="{mid}" viewBox="0 0 10 8" refX="8.8" refY="4" '
                f'markerWidth="7.5" markerHeight="6" orient="auto-start-reverse">'
                f'<path d="M 0.5,0.8 L 9.2,4 L 0.5,7.2 L 2.2,4 Z" fill="{col}"/>'
                f'</marker>'
            )
        return (
            "<defs>\n"
            + "\n".join(markers)
            + '\n<filter id="sh" x="-12%" y="-12%" width="128%" height="132%">'
            + '<feDropShadow dx="0" dy="1.8" stdDeviation="2.2" flood-color="#000000" flood-opacity="0.075"/>'
            + "</filter>\n"
            + '<radialGradient id="sphereGrad" cx="35%" cy="30%" r="68%">'
            + '<stop offset="0%" stop-color="#F8FBFF"/>'
            + '<stop offset="48%" stop-color="#DCE6F2"/>'
            + '<stop offset="85%" stop-color="#B0C0D4"/>'
            + '<stop offset="100%" stop-color="#8C9DB5"/>'
            + "</radialGradient>\n"
            + "</defs>"
        )

    def to_svg(self) -> str:
        body = "\n".join(self.els)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">\n'
            f"{self._defs()}\n"
            f'<rect width="{self.w}" height="{self.h}" fill="#FFFFFF"/>\n'
            f"{body}\n"
            f"</svg>\n"
        )

    def save(self, stem_path: Path):
        """Write standalone .svg and render 3x retina .png via headless Chrome."""
        svg_path = stem_path.with_suffix(".svg")
        png_path = stem_path.with_suffix(".png")
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_code = self.to_svg()
        svg_path.write_text(svg_code, encoding="utf-8")

        html = (
            "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><style>"
            "*{margin:0;padding:0;box-sizing:border-box;}"
            f"html,body{{width:{self.w}px;height:{self.h}px;background:#fff;overflow:hidden;}}"
            "</style></head><body>"
            f"{svg_code}"
            "</body></html>"
        )
        with tempfile.TemporaryDirectory() as td:
            hp = Path(td) / "fig.html"
            hp.write_text(html, encoding="utf-8")
            subprocess.run(
                [
                    "google-chrome",
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--hide-scrollbars",
                    "--force-device-scale-factor=3",
                    f"--window-size={self.w},{self.h}",
                    f"--screenshot={png_path}",
                    f"file://{hp}",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        im = Image.open(png_path)
        assert im.size == (self.w * 3, self.h * 3), f"Unexpected PNG size {im.size}"
        return svg_path, png_path

    # --- Basic Typography & Layout Primitives ---

    def pill_label(
        self,
        x: float,
        y: float,
        markup: str,
        *,
        fs: float = 12.2,
        font: str = SERIF,
        color: str = C["red"],
        italic: bool = True,
        bold: bool = True,
        pad_x: float = 6,
        pad_y: float = 3,
        w_est: float | None = None,
    ):
        """Draw a label over a crisp white halo pill so curves never strike through text."""
        # Strip simple XML tags to estimate width safely
        import re
        plain = re.sub(r"<[^>]+>", "", markup)
        w = w_est if w_est is not None else max(32.0, len(plain) * fs * 0.56 + pad_x * 2)
        h = fs + pad_y * 2 + 2
        self.add(f'<rect x="{x - w*0.5:.1f}" y="{y - h*0.5:.1f}" width="{w:.1f}" height="{h:.1f}" rx="5" fill="#FFFFFF" opacity="0.94"/>')
        self.label(x, y, markup, fs=fs, font=font, color=color, bold=bold, italic=italic)

    def section_title(self, x: float, y: float, title: str, subtitle: str = "", *, fs: float = 21):
        self.add(
            f'<text x="{x}" y="{y}" font-family="{SERIF}" font-size="{fs}" '
            f'font-weight="700" fill="{C["ink"]}">{_esc(title)}</text>'
        )
        if subtitle:
            self.add(
                f'<text x="{x}" y="{y + 20}" font-family="{SANS}" font-size="12.2" '
                f'fill="{C["muted"]}">{_esc(subtitle)}</text>'
            )

    def label(
        self,
        x: float,
        y: float,
        markup: str,
        *,
        fs: float = 14,
        font: str = SERIF,
        color: str = C["ink"],
        anchor: str = "middle",
        bold: bool = False,
        italic: bool = False,
    ):
        fw = ' font-weight="700"' if bold else ""
        fi = ' font-style="italic"' if italic else ""
        self.add(
            f'<text x="{x}" y="{y}" font-family="{font}" font-size="{fs}"'
            f'{fw}{fi} fill="{color}" text-anchor="{anchor}" dominant-baseline="middle">{markup}</text>'
        )

    def dashed_divider(self, x1: float, y1: float, x2: float, y2: float):
        self.add(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{C["divider"]}" '
            f'stroke-width="2.1" stroke-dasharray="7,6" stroke-linecap="round"/>'
        )

    def gray_pill(self, x: float, y: float, w: float, h: float, *, rx: float = 14, fill: str = C["pill"]):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"/>')

    def node(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        sub: str = "",
        *,
        fill: str = C["yellow"],
        stroke: str = C["stroke"],
        sw: float = 1.5,
        rx: float = 10,
        fs: float = 15.5,
        sub_fs: float = 11.8,
        title_color: str = C["ink"],
        sub_color: str = C["muted"],
        shadow: bool = True,
        bold: bool = False,
        serif: bool = True,
    ):
        flt = ' filter="url(#sh)"' if shadow else ""
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{flt}/>'
        )
        cx = x + w * 0.5
        ff = SERIF if serif else SANS
        fw = ' font-weight="700"' if bold else ""
        if sub:
            self.add(
                f'<text x="{cx}" y="{y + h * 0.39}" font-family="{ff}" font-size="{fs}"{fw} '
                f'fill="{title_color}" text-anchor="middle" dominant-baseline="middle">{title}</text>'
            )
            self.add(
                f'<text x="{cx}" y="{y + h * 0.72}" font-family="{SANS}" font-size="{sub_fs}" '
                f'fill="{sub_color}" text-anchor="middle" dominant-baseline="middle">{sub}</text>'
            )
        else:
            # Support multi-line title via '\n'
            lines = title.split("\n")
            if len(lines) == 1:
                self.add(
                    f'<text x="{cx}" y="{y + h * 0.51}" font-family="{ff}" font-size="{fs}"{fw} '
                    f'fill="{title_color}" text-anchor="middle" dominant-baseline="middle">{lines[0]}</text>'
                )
            else:
                lh = fs * 1.24
                y0 = y + h * 0.5 - (len(lines) - 1) * lh * 0.5
                for i, ln in enumerate(lines):
                    self.add(
                        f'<text x="{cx}" y="{y0 + i * lh}" font-family="{ff}" font-size="{fs}"{fw} '
                        f'fill="{title_color}" text-anchor="middle" dominant-baseline="middle">{ln}</text>'
                    )

    def chip(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        markup: str,
        *,
        fill: str = C["white"],
        stroke: str = C["stroke"],
        sw: float = 1.4,
        rx: float = 7,
        fs: float = 16.5,
        italic: bool = True,
        color: str = C["ink"],
    ):
        fi = ' font-style="italic"' if italic else ""
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        self.add(
            f'<text x="{x + w * 0.5}" y="{y + h * 0.52}" font-family="{SERIF}" font-size="{fs}"{fi} '
            f'fill="{color}" text-anchor="middle" dominant-baseline="middle">{markup}</text>'
        )

    def badge(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        fill: str = C["teal"],
        stroke: str = C["teal_dark"],
        color: str = C["teal_dark"],
        fs: float = 12.2,
    ):
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h * 0.5}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        self.add(
            f'<text x="{x + w * 0.5}" y="{y + h * 0.52}" font-family="{SANS}" font-size="{fs}" '
            f'font-weight="600" fill="{color}" text-anchor="middle" dominant-baseline="middle">{text}</text>'
        )

    def tab_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        tab_text: str,
        tab_fill: str,
        *,
        tab_w: float | None = None,
        card_fill: str = C["card"],
        stroke: str = C["stroke"],
    ):
        """Worked-example rounded card with floating colored header pill (DeepSeek/RLVR style)."""
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="15" '
            f'fill="{card_fill}" stroke="{stroke}" stroke-width="1.4" filter="url(#sh)"/>'
        )
        tw = tab_w if tab_w is not None else min(w - 28, max(124, len(tab_text) * 8.4 + 26))
        th = 28
        tx = x + (w - tw) * 0.5
        ty = y - th * 0.5
        self.add(
            f'<rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="7" '
            f'fill="{tab_fill}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        self.add(
            f'<text x="{tx + tw * 0.5}" y="{ty + th * 0.53}" font-family="{SANS}" font-size="12.8" '
            f'font-weight="600" fill="#18181B" text-anchor="middle" dominant-baseline="middle">{_esc(tab_text)}</text>'
        )

    def op_circle(self, cx: float, cy: float, r: float, symbol: str, *, fill: str = "#FFFFFF", stroke: str = C["stroke"], color: str = C["ink"], fs: float = 15):
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        self.add(
            f'<text x="{cx}" y="{cy + 0.8}" font-family="{SANS}" font-size="{fs}" font-weight="700" '
            f'fill="{color}" text-anchor="middle" dominant-baseline="middle">{symbol}</text>'
        )

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = C["stroke"],
        marker: str = "arr",
        sw: float = 1.6,
        dash: str = "",
    ):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#{marker})"' if marker else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{da}{mk}/>')

    def curve(
        self,
        d: str,
        *,
        color: str = C["stroke"],
        marker: str = "arr",
        sw: float = 1.6,
        dash: str = "",
    ):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#{marker})"' if marker else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"{da}{mk}/>')

    def legend_pill(self, x: float, y: float, items: list[tuple[str, str]], *, w: float = 122, item_h: float = 42, gap: float = 11):
        """Exact DeepSeekMath right-side borderless gray legend container."""
        pad = 12
        h = pad * 2 + len(items) * item_h + max(0, len(items) - 1) * gap
        self.gray_pill(x, y, w, h, rx=14)
        for i, (label, fill) in enumerate(items):
            by = y + pad + i * (item_h + gap)
            self.node(
                x + 11,
                by,
                w - 22,
                item_h,
                label,
                fill=fill,
                rx=8,
                fs=12.6,
                sw=1.35,
                shadow=False,
            )

    # --- Bespoke Domain Vector Artwork (Multi-Floor Maze, HL-Gauss, Q-Head, Hypersphere) ---

    def mini_maze(self, x: float, y: float, size: float, *, mode: str = "full", show_coords: bool = False):
        """Hand-drawn crisp vector Multi-Floor Maze dungeon tile visual."""
        n = 7
        cell = size / n
        # Outer subtle shadow frame
        self.add(
            f'<rect x="{x}" y="{y}" width="{size}" height="{size}" rx="7" '
            f'fill="#F8FAFC" stroke="{C["stroke"]}" stroke-width="1.4" filter="url(#sh)"/>'
        )
        if mode == "collapsed":
            # Blurred scalar pink/coral dot representing AdaptiveAvgPool2d(1)
            self.add(f'<rect x="{x+2}" y="{y+2}" width="{size-4}" height="{size-4}" rx="5" fill="#FADBD8"/>')
            self.add(f'<circle cx="{x + size*0.5}" cy="{y + size*0.5}" r="{size*0.24}" fill="#E6B0AA" stroke="{C["red"]}" stroke-width="1.2" stroke-dasharray="3,2"/>')
            self.label(x + size * 0.5, y + size * 0.51, "1×1", fs=14, font=SANS, color=C["red"], bold=True)
            return

        walls = {
            (0, 0), (0, 1), (0, 5), (0, 6),
            (1, 1), (1, 4), (2, 1), (2, 4),
            (4, 1), (4, 2), (4, 5), (5, 2), (5, 5), (6, 0), (6, 6),
        }
        wave_d = {"wave0": 1, "wave2": 2, "wave5": 5}.get(mode, -1)

        # Draw grid cells
        for r in range(n):
            for c in range(n):
                cx = x + c * cell
                cy = y + r * cell
                if (r, c) in walls:
                    self.add(f'<rect x="{cx+0.8}" y="{cy+0.8}" width="{cell-1.6}" height="{cell-1.6}" rx="2" fill="#475569"/>')
                else:
                    fc = "#FFFFFF"
                    if wave_d >= 0:
                        d = max(abs(r - 3), abs(c - 3))
                        if d <= wave_d:
                            t = 1.0 - d / (wave_d + 1.4)
                            r_c = int(255 - 125 * t)
                            g_c = int(255 - 55 * t)
                            b_c = 255
                            fc = f"#{r_c:02x}{g_c:02x}{b_c:02x}"
                    self.add(f'<rect x="{cx+0.4}" y="{cy+0.4}" width="{cell-0.8}" height="{cell-0.8}" fill="{fc}" stroke="#E2E8F0" stroke-width="0.6"/>')

        if mode == "path":
            # Draw orange BFS optimal path trace: Agent(3,3) -> Key(1,5) -> Door(3,5) -> Goal(5,3)
            pts = [(3.5, 3.5), (3.5, 2.5), (1.5, 2.5), (1.5, 5.5), (3.5, 5.5), (3.5, 4.5), (5.5, 4.5), (5.5, 3.5)]
            d = " ".join(("M" if i == 0 else "L") + f" {x + pc * cell:.1f},{y + pr * cell:.1f}" for i, (pr, pc) in enumerate(pts))
            self.add(f'<path d="{d}" fill="none" stroke="{C["orange"]}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="4,2.5"/>')

        # Hand-crafted mini entity icons!
        # 1. Agent at (3, 3) — blue circle with white visor dot
        ax, ay = x + 3.5 * cell, y + 3.5 * cell
        self.add(f'<circle cx="{ax}" cy="{ay}" r="{cell*0.36}" fill="#2563EB" stroke="#1E3A8A" stroke-width="1.0"/>')
        self.add(f'<circle cx="{ax + cell*0.12}" cy="{ay - cell*0.06}" r="{cell*0.10}" fill="#FFFFFF"/>')

        # 2. Key at (1, 5) — golden bow + shaft
        kx, ky = x + 5.5 * cell, y + 1.5 * cell
        self.add(f'<circle cx="{kx - cell*0.14}" cy="{ky}" r="{cell*0.18}" fill="#FACC15" stroke="#A16207" stroke-width="0.9"/>')
        self.add(f'<line x1="{kx + cell*0.04}" y1="{ky}" x2="{kx + cell*0.30}" y2="{ky}" stroke="#A16207" stroke-width="1.5" stroke-linecap="round"/>')
        self.add(f'<line x1="{kx + cell*0.22}" y1="{ky}" x2="{kx + cell*0.22}" y2="{ky + cell*0.16}" stroke="#A16207" stroke-width="1.2"/>')

        # 3. Locked Door at (3, 5) — orange door with tiny keyhole
        dx_i, dy_i = x + 5 * cell, y + 3 * cell
        self.add(f'<rect x="{dx_i + cell*0.15}" y="{dy_i + cell*0.12}" width="{cell*0.70}" height="{cell*0.76}" rx="1.8" fill="#FB923C" stroke="#9A3412" stroke-width="0.9"/>')
        self.add(f'<circle cx="{dx_i + cell*0.50}" cy="{dy_i + cell*0.48}" r="{cell*0.11}" fill="#7C2D12"/>')

        # 4. Enemy at (2, 2) — crimson diamond/chaser (when mode != wave)
        if mode in ("full", "path"):
            ex, ey = x + 2.5 * cell, y + 2.5 * cell
            r_e = cell * 0.34
            self.add(f'<polygon points="{ex},{ey-r_e} {ex+r_e},{ey} {ex},{ey+r_e} {ex-r_e},{ey}" fill="#EF4444" stroke="#991B1B" stroke-width="0.9"/>')

        # 5. Goal / Stairs at (5, 3) — bright green 5-point star
        gx, gy = x + 3.5 * cell, y + 5.5 * cell
        star_pts = []
        for i in range(10):
            ang = math.radians(-90 + i * 36)
            rr = cell * (0.37 if i % 2 == 0 else 0.16)
            star_pts.append(f"{gx + rr * math.cos(ang):.1f},{gy + rr * math.sin(ang):.1f}")
        self.add(f'<polygon points="{" ".join(star_pts)}" fill="#22C55E" stroke="#166534" stroke-width="0.8"/>')

        # Outer crisp border
        self.add(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" rx="7" fill="none" stroke="{C["stroke"]}" stroke-width="1.4"/>')

        if show_coords:
            # Tiny subtle (x, y) axis indicator arrows along top & left of maze
            self.arrow(x + 6, y - 8, x + size - 6, y - 8, color=C["blue_dark"], marker="arr-blue", sw=1.2)
            self.label(x + size + 10, y - 8, "x", fs=11, color=C["blue_dark"], italic=True)
            self.arrow(x - 8, y + 6, x - 8, y + size - 6, color=C["blue_dark"], marker="arr-blue", sw=1.2)
            self.label(x - 8, y + size + 9, "y", fs=11, color=C["blue_dark"], italic=True)

    def mini_hlgauss(self, x: float, y: float, w: float, h: float):
        """Crisp SVG 51-bin Symlog HL-Gauss bar chart + smooth Gaussian curve."""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#FFFFFF" stroke="{C["stroke"]}" stroke-width="1.3"/>')
        bx0, bx1 = x + 10, x + w - 10
        by_base = y + h - 15
        bar_max_h = h - 26
        nb = 21
        xs = np.linspace(-5.0, 5.0, nb)
        mu, sig = 1.4, 0.78
        probs = np.exp(-0.5 * ((xs - mu) / sig) ** 2)
        bw = (bx1 - bx0) / nb
        for i, p in enumerate(probs):
            bh = max(1.5, float(p) * bar_max_h * 0.90)
            col = "#8EC07C" if abs(xs[i] - mu) < 1.9 else "#DCEFD8"
            self.add(
                f'<rect x="{bx0 + i * bw + 0.8:.1f}" y="{by_base - bh:.1f}" '
                f'width="{bw - 1.6:.1f}" height="{bh:.1f}" rx="1.0" fill="{col}" stroke="#4A7C44" stroke-width="0.5"/>'
            )
        # Smooth bell curve
        gx = np.linspace(bx0, bx1, 60)
        gt = np.linspace(-5.0, 5.0, 60)
        gy = by_base - np.exp(-0.5 * ((gt - mu) / sig) ** 2) * bar_max_h * 0.94
        d = " ".join(("M" if i == 0 else "L") + f" {px:.1f},{py:.1f}" for i, (px, py) in enumerate(zip(gx, gy)))
        self.add(f'<path d="{d}" fill="none" stroke="{C["green_dark"]}" stroke-width="1.6"/>')
        self.add(f'<line x1="{bx0}" y1="{by_base}" x2="{bx1}" y2="{by_base}" stroke="{C["stroke"]}" stroke-width="1.0"/>')
        self.label(bx0 + 3, by_base + 9, "−5", fs=9.5, font=SANS, color=C["muted"], anchor="start")
        self.label((bx0 + bx1) * 0.5, by_base + 9, "51 symlog bins", fs=9.5, font=SANS, color=C["muted"])
        self.label(bx1 - 3, by_base + 9, "+5", fs=9.5, font=SANS, color=C["muted"], anchor="end")

    def mini_q_heatmap(self, x: float, y: float, w: float, h: float):
        """Crisp SVG 10-action × 25-column distributional Q-head strip."""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="#FFFFFF" stroke="{C["stroke"]}" stroke-width="1.3"/>')
        gx0, gy0, gw, gh = x + 10, y + 8, w - 20, h - 22
        nb = 22
        rh = gh / 10.0
        cw = gw / nb
        xs = np.linspace(-5.0, 5.0, nb)
        mus = [1.5, 0.3, -0.9, 2.5, -1.6, -1.3, -1.5, -1.1, 1.1, 0.1]
        for r in range(10):
            vals = np.exp(-0.5 * ((xs - mus[r]) / 0.80) ** 2)
            for c, v in enumerate(vals):
                if r == 3:
                    # Best valid action highlighted in crisp green
                    rr = int(255 - 195 * v)
                    gg = int(255 - 95 * v)
                    bb = int(255 - 185 * v)
                else:
                    rr = int(255 - 180 * v)
                    gg = int(255 - 135 * v)
                    bb = int(255 - 45 * v)
                self.add(f'<rect x="{gx0 + c*cw:.1f}" y="{gy0 + r*rh:.1f}" width="{cw+0.3:.1f}" height="{rh+0.2:.1f}" fill="#{rr:02x}{gg:02x}{bb:02x}"/>')
        self.add(f'<rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" fill="none" stroke="#64748B" stroke-width="0.8"/>')
        self.label(x + w * 0.5, y + h - 7, "10 actions × 51 symlog bins", fs=9.5, font=SANS, color=C["muted"])

    def hypersphere_3d(self, cx: float, cy: float, R: float):
        """Photorealistic SVG radial-shaded 3D Unit Hypersphere S^{255} with LERP projection."""
        # Shaded sphere
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="url(#sphereGrad)" stroke="#5A6C82" stroke-width="1.4" filter="url(#sh)"/>')
        # Equator dashed ellipse
        self.add(
            f'<ellipse cx="{cx}" cy="{cy}" rx="{R}" ry="{R * 0.27:.1f}" '
            f'fill="none" stroke="#64748B" stroke-width="1.0" stroke-dasharray="4,3.5" opacity="0.75"/>'
        )
        # Origin dot
        self.add(f'<circle cx="{cx}" cy="{cy}" r="3.2" fill="{C["ink"]}"/>')

        # Unit vectors x (132 deg) and h (26 deg)
        ax_r = math.radians(-130)  # SVG y points down -> negative angle = upper half!
        ah_r = math.radians(-26)
        px, py = cx + R * math.cos(ax_r), cy + R * math.sin(ax_r)
        hx, hy = cx + R * math.cos(ah_r), cy + R * math.sin(ah_r)

        # Chord point u = (1-a)x + a*h
        al = 0.42
        ux = (1 - al) * px + al * hx
        uy = (1 - al) * py + al * hy
        du = math.hypot(ux - cx, uy - cy)
        ox = cx + R * (ux - cx) / du
        oy = cy + R * (uy - cy) / du

        # Arrows from origin
        self.arrow(cx, cy, px, py, color=C["blue_dark"], marker="arr-blue", sw=1.8)
        self.arrow(cx, cy, hx, hy, color=C["teal_dark"], marker="arr-teal", sw=1.8)
        # Dashed golden chord between x and h
        self.add(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" stroke="#B7791F" stroke-width="1.6" stroke-dasharray="5,3"/>')
        # Coral projection arrow from chord to sphere surface
        self.arrow(ux, uy, ox, oy, color=C["red"], marker="arr-red", sw=2.1)

        # Surface markers
        for mx, my, col in ((px, py, C["blue_dark"]), (hx, hy, C["teal_dark"]), (ux, uy, "#B7791F"), (ox, oy, C["red"])):
            self.add(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="4.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')

        # Labels cleanly placed outside sphere / clear of radii
        self.label(px - 10, py - 8, f"{m_sup('x ∈ S', '255', italic_base=True)}", fs=14, color=C["blue_dark"], anchor="end", bold=True)
        self.label(hx + 10, hy - 6, f"{m_sup('h ∈ S', '255', italic_base=True)}", fs=14, color=C["teal_dark"], anchor="start", bold=True)
        self.label(ox + 2, oy - 16, m_sub("x", "out", italic_sub=False), fs=15, color=C["red"], bold=True)
        # Subtle white pill behind (1-alpha)x + alpha h below chord
        self.add(f'<rect x="{ux - 54:.1f}" y="{uy + 9:.1f}" width="102" height="20" rx="5" fill="#FFFFFF" opacity="0.86"/>')
        self.label(ux - 3, uy + 19.5, "(1−α)x + αh", fs=12.5, color="#8F5B00", italic=True, bold=True)
        self.label(cx, cy + R + 22, f"Unit Hypersphere {m_sup('S', '255', italic_base=True)}  (‖x‖₂ = 1)", fs=13.5, color=C["ink"], bold=True)


# =============================================================================
# 1. arch01_baseline_vs_coordspatial (DeepSeekMath Top-vs-Bottom Comparison!)
# =============================================================================


def build_arch01(out_dir: Path):
    svg = SVGCanvas(1180, 620)

    # --- TOP: Baseline CNN (SmallDictExtractor) ---
    svg.section_title(38, 46, "Baseline CNN", "SmallDictExtractor · PPO / A2C Wave 1  (79% stationary · 18.1% Test)")

    svg.mini_maze(44, 96, 92, mode="full")
    svg.label(90, 203, f"{m_sub('o', 'vis')}  (16×9×9)", fs=12.5, color=C["muted"])
    svg.chip(54, 224, 72, 34, m_sub("o", "vec"), fs=15.5)
    svg.label(90, 270, "(15,)", fs=11, font=SANS, color=C["muted"])

    svg.node(184, 112, 134, 60, "2-Layer CNN", "3×3 (32 → 64)", fill=C["yellow"])
    svg.node(184, 214, 134, 52, "Vec MLP", "15 → 64 → 64", fill=C["yellow"])
    svg.arrow(138, 142, 182, 142)
    svg.arrow(128, 240, 182, 240)

    # Spatial Collapse Bottleneck
    svg.node(368, 108, 144, 68, "1×1 AvgPool", "Spatial Collapse", fill=C["rose"], title_color="#7A1C1C", sub_color="#991B1B")
    svg.mini_maze(536, 112, 60, mode="collapsed")
    svg.arrow(320, 142, 366, 142)
    svg.arrow(514, 142, 534, 142, color=C["red"], marker="arr-red")

    # Concat & Fusion
    svg.gray_pill(634, 114, 82, 130, rx=12)
    svg.chip(646, 126, 58, 38, "64", italic=False, fill=C["rose"], fs=14.5)
    svg.chip(646, 194, 58, 38, "64", italic=False, fill=C["yellow"], fs=14.5)
    svg.label(675, 178, "‖", fs=14.5, font=SANS, color=C["muted"], bold=True)
    svg.label(675, 258, "cat (128)", fs=11, font=SANS, color=C["muted"])
    svg.arrow(598, 145, 644, 145)
    svg.curve("M 320,240 C 460,240 530,213 644,213")

    svg.node(756, 146, 118, 66, "Fusion", "128 → 128", fill=C["blue"])
    svg.arrow(718, 179, 754, 179)

    svg.node(910, 146, 130, 66, "Policy Model", f"{m_sub('π', 'θ')} (unmasked)", fill=C["yellow"])
    svg.arrow(876, 179, 908, 179)

    svg.chip(1072, 159, 44, 40, m_sub("a", "t"), fs=17)
    svg.arrow(1042, 179, 1070, 179)

    # --- SINGLE DEEPSEEK-STYLE HORIZONTAL DASHED DIVIDER ---
    svg.dashed_divider(38, 300, 1000, 300)

    # --- BOTTOM: CoordSpatial + Action Mask (M1–M3) ---
    svg.section_title(38, 338, "CoordSpatial + Mask", "M1–M3 · IMPALA ResNet + CoordConv + 3-Branch Readout  (4% stationary · 58.9% Test)")

    svg.mini_maze(44, 396, 92, mode="full", show_coords=True)
    svg.label(90, 504, "vis ⊕ (dx, dy)", fs=12.5, color=C["blue_dark"], italic=True)
    svg.chip(54, 530, 72, 34, m_sub("o", "vec"), fs=15.5)
    svg.label(90, 576, "(15,) / (60,)", fs=11, font=SANS, color=C["muted"])

    svg.node(184, 412, 140, 62, "IMPALA Stem", "ResBlocks 32→64", fill=C["yellow"])
    svg.node(184, 520, 140, 52, "Vec Net", "LN · V → 64", fill=C["yellow"])
    svg.arrow(138, 443, 182, 443)
    svg.arrow(128, 546, 182, 546)

    # DeepSeekMath-style borderless gray pill cradling the 3 spatial readout branches!
    svg.gray_pill(368, 378, 168, 148, rx=14)
    svg.chip(380, 390, 144, 34, "3×3 Pool (144)", italic=False, fill=C["blue"], fs=13.2)
    svg.chip(380, 435, 144, 34, "Center 3×3 (72)", italic=False, fill=C["lavender"], fs=13.2)
    svg.chip(380, 480, 144, 34, "Global Max (64)", italic=False, fill=C["teal"], fs=13.2)

    svg.curve("M 326,443 C 348,443 352,407 378,407")
    svg.arrow(326, 443, 378, 452)
    svg.curve("M 326,443 C 348,443 352,497 378,497")

    # LN Fusion -> Policy -> Action Mask -> a* (evenly spread 4 incoming arrowheads at 459, 475, 491, 507!)
    svg.node(584, 450, 126, 66, "LN Fusion", "344 → 128", fill=C["blue"])
    svg.curve("M 526,407 C 556,407 556,459 582,459")
    svg.curve("M 526,452 C 554,452 554,475 582,475")
    svg.curve("M 526,497 C 554,497 556,491 582,491")
    svg.curve("M 326,546 C 470,546 530,507 582,507")

    svg.node(746, 450, 126, 66, "Policy Model", f"{m_sub('π', 'θ')} (MaskablePPO)", fill=C["yellow"])
    svg.arrow(712, 483, 744, 483)

    svg.node(908, 450, 126, 66, "Action Mask", "Invalid → −∞", fill=C["green"], title_color=C["green_dark"])
    svg.arrow(874, 483, 906, 483)

    svg.chip(1070, 463, 46, 40, m_sup("a", "*", italic_base=True), fs=17)
    svg.arrow(1036, 483, 1068, 483)

    # Right-side DeepSeekMath Legend Pill
    svg.legend_pill(
        1030,
        228,
        [
            ("Trained\nModels", C["yellow"]),
            ("Spatial\nFusion", C["blue"]),
            ("Action\nMask", C["green"]),
            ("Bottleneck", C["rose"]),
        ],
        w=120,
        item_h=40,
        gap=9,
    )

    svg.save(out_dir / "arch01_baseline_vs_coordspatial")


# =============================================================================
# 2. arch02_relational_mhsa_and_lstm (M4 Relational MHSA + M8 RecurrentPPO)
# =============================================================================


def build_arch02(out_dir: Path):
    svg = SVGCanvas(1180, 650)

    # --- TOP: M4 Relational MHSA ---
    svg.section_title(38, 42, "M4: Relational MHSA", "Zambaldi et al. (ICLR'19) + Pre-LN GTrXL (ICML'20)")

    svg.mini_maze(44, 110, 86, mode="full", show_coords=True)
    svg.chip(54, 222, 66, 32, m_sub("o", "vec"), fs=15)

    svg.node(166, 122, 112, 58, "Conv Stem", "32 → 64", fill=C["blue"])
    svg.node(166, 212, 112, 50, "CLS Proj", "LN · 64", fill=C["blue"])
    svg.arrow(132, 151, 164, 151)
    svg.arrow(122, 238, 164, 238)

    # Borderless gray grouping pill for Token Sequence [t_1, t_2, ..., t_81, CLS] — ZERO X-crossing!
    svg.gray_pill(318, 98, 92, 186, rx=14)
    svg.chip(330, 110, 68, 30, m_sub("t", "1"), fs=14.5)
    svg.chip(330, 148, 68, 30, m_sub("t", "2"), fs=14.5)
    svg.label(364, 190, "···", fs=16, font=SANS, color=C["muted"], bold=True)
    svg.chip(330, 204, 68, 30, m_sub("t", "81"), fs=14.5)
    svg.chip(330, 242, 68, 30, "CLS", italic=False, fill=C["yellow"], fs=13)
    svg.label(364, 298, "82 tokens (d=64)", fs=11.5, font=SANS, color=C["muted"])

    svg.arrow(280, 151, 316, 151)
    svg.curve("M 280,237 C 302,237 302,257 328,257")

    # Hero 2x Pre-LN MHSA block with graceful arched attention ribbons cleanly overhead!
    svg.node(460, 154, 174, 78, "2× Pre-LN MHSA", "4 Heads · FFN 128 · ReLU", fill=C["yellow"], bold=True)
    svg.arrow(412, 193, 458, 193)

    ent_specs = [
        (476, "CLS", C["yellow"]),
        (526, "Key", "#FEF08A"),
        (576, "Door", "#FED7AA"),
        (626, "Enemy", C["rose"]),
    ]
    svg.curve("M 476,112 C 495,78 557,78 576,112", color=C["purple_dark"], marker="", sw=1.35)
    svg.curve("M 526,112 C 544,86 608,86 626,112", color=C["purple_dark"], marker="", sw=1.35)
    svg.curve("M 476,112 C 510,64 592,64 626,112", color=C["purple_dark"], marker="", sw=1.1, dash="4,3")
    svg.curve("M 526,112 C 540,96 562,96 576,112", color=C["purple_dark"], marker="", sw=1.35)
    for ex, elbl, efill in ent_specs:
        svg.add(f'<rect x="{ex-21}" y="110" width="42" height="22" rx="11" fill="{efill}" stroke="{C["purple_dark"]}" stroke-width="1.1"/>')
        svg.label(ex, 121.5, elbl, fs=10.5, font=SANS, color=C["ink"], bold=True)
    svg.label(551, 56, "pairwise self-attention", fs=11.5, font=SANS, color=C["purple_dark"], italic=True)
    svg.add(f'<line x1="547" y1="132" x2="547" y2="152" stroke="{C["purple_dark"]}" stroke-width="1.1" stroke-dasharray="3,2"/>')

    # Readout gray pill [CLS, Max, Mean, Center 3x3]
    svg.gray_pill(682, 98, 132, 186, rx=14)
    svg.chip(694, 110, 108, 33, "CLS (64)", italic=False, fill=C["yellow"], fs=12.6)
    svg.chip(694, 152, 108, 33, "Max (64)", italic=False, fill=C["blue"], fs=12.6)
    svg.chip(694, 194, 108, 33, "Mean (64)", italic=False, fill=C["teal"], fs=12.6)
    svg.chip(694, 236, 108, 33, "Center 3×3 (72)", italic=False, fill=C["lavender"], fs=12.0)

    for ty in (126, 168, 210, 252):
        svg.curve(f"M 636,193 C 660,193 660,{ty} 692,{ty}")

    svg.node(858, 160, 116, 66, "LN Fusion", "264 → 128", fill=C["blue"])
    svg.arrow(816, 193, 856, 193)

    svg.node(1008, 160, 128, 66, "Policy Model", "MaskablePPO", fill=C["yellow"])
    svg.arrow(976, 193, 1006, 193)

    # --- SINGLE HORIZONTAL DASHED DIVIDER ---
    svg.dashed_divider(38, 322, 1000, 322)

    # --- BOTTOM: M8 RecurrentPPO (Decoupled Actor & Critic LSTM) ---
    svg.section_title(38, 356, "M8: RecurrentPPO", "Ni et al. (ICML'22) · Decoupled 1-layer Actor & Critic LSTMs (H = 128)")

    svg.mini_maze(44, 454, 78, mode="full")
    svg.label(83, 548, m_sub("o", "t"), fs=15.5, italic=True)

    svg.node(156, 462, 126, 62, "CoordSpatial", "Shared (128)", fill=C["blue"])
    svg.arrow(124, 493, 154, 493)

    svg.chip(312, 474, 44, 38, m_sub("z", "t"), fs=16.5)
    svg.arrow(284, 493, 310, 493)

    # Unrolled Actor LSTM row (y=404) & Critic LSTM row (y=536)
    xs_t = [414, 588, 762]
    tlbls = ["t−1", "t", "t+1"]
    for i, (tx, tl) in enumerate(zip(xs_t, tlbls)):
        hl = i == 1
        svg.node(
            tx, 404, 106, 54,
            f"LSTM_π ({tl})" if False else f"LSTM<tspan dy='4' font-size='70%' font-style='italic'>π</tspan><tspan dy='-4'> ({tl})</tspan>",
            "h_π, c_π" if False else "",
            fill=C["yellow"] if hl else "#FFF9E6",
            sw=1.8 if hl else 1.3,
            fs=14.5,
            shadow=hl,
        )
        svg.node(
            tx, 542, 106, 54,
            f"LSTM<tspan dy='4' font-size='70%' font-style='italic'>V</tspan><tspan dy='-4'> ({tl})</tspan>",
            fill=C["rose"] if hl else "#FDF0EF",
            sw=1.8 if hl else 1.3,
            fs=14.5,
            shadow=hl,
        )

    # Episode Reset Gates (⊙) cleanly between steps on BOTH rows!
    for gx, rlbl in ((554, "1−d<tspan dy='3' font-size='72%'>t</tspan>"), (728, "1−d<tspan dy='3' font-size='72%'>t+1</tspan>")):
        svg.arrow(gx - 33, 431, gx - 14, 431, marker="")
        svg.op_circle(gx, 431, 12, "⊙", fill="#FEF2F2", stroke=C["red"], color=C["red"], fs=13)
        svg.arrow(gx + 13, 431, gx + 33, 431)
        svg.label(gx, 406, rlbl, fs=11.5, color=C["red"], italic=True)

        svg.arrow(gx - 33, 569, gx - 14, 569, marker="")
        svg.op_circle(gx, 569, 12, "⊙", fill="#FEF2F2", stroke=C["red"], color=C["red"], fs=13)
        svg.arrow(gx + 13, 569, gx + 33, 569)
        svg.label(gx, 594, rlbl, fs=11.5, color=C["red"], italic=True)

    # Smooth Bezier routing from z_t into LSTM_pi(t) and LSTM_V(t) — center corridor 100% pure z_t!
    svg.curve("M 358,493 C 470,493 641,496 641,460", color=C["stroke"], sw=1.6)
    svg.curve("M 358,493 C 470,493 641,490 641,540", color=C["stroke"], sw=1.6)
    # Faded stubs for z_{t-1} and z_{t+1} entering cleanly from OUTSIDE the middle corridor (above pi, below V)!
    for zx, zlbl in ((467, m_sub("z", "t−1")), (815, m_sub("z", "t+1"))):
        svg.arrow(zx, 384, zx, 402, color="#94A3B8", marker="arr-gray", sw=1.2, dash="3,2")
        svg.label(zx, 374, zlbl, fs=11.5, color="#64748B", italic=True)
        svg.arrow(zx, 616, zx, 598, color="#94A3B8", marker="arr-gray", sw=1.2, dash="3,2")
        svg.label(zx, 626, zlbl, fs=11.5, color="#64748B", italic=True)

    # Actor & Critic Heads on right
    svg.node(906, 400, 128, 62, "Policy Head", f"{m_sub('π', 'θ')} (unmasked)", fill=C["yellow"])
    svg.node(906, 538, 128, 62, "Value Head", f"{m_sub('V', 'φ')} (isolated)", fill=C["rose"])
    svg.arrow(870, 431, 904, 431)
    svg.arrow(870, 569, 904, 569)

    svg.chip(1062, 412, 42, 38, m_sub("a", "t"), fs=16.5)
    svg.chip(1062, 550, 42, 38, m_sub("v", "t"), fs=16.5)
    svg.arrow(1036, 431, 1060, 431)
    svg.arrow(1036, 569, 1060, 569)

    # Right-side legend cleanly nestled in bottom-right? Even better, top-right/mid-right!
    svg.legend_pill(
        1036,
        244,
        [
            ("Actor /\nTrained", C["yellow"]),
            ("Critic /\nValue", C["rose"]),
            ("Shared\nEncoder", C["blue"]),
        ],
        w=116,
        item_h=38,
        gap=9,
    )

    svg.save(out_dir / "arch02_relational_mhsa_and_lstm")


# =============================================================================
# 3. arch03_simba_vs_simbav2 (Side-by-Side Sculptural PPTX + 3D Hypersphere!)
# =============================================================================


def build_arch03(out_dir: Path):
    svg = SVGCanvas(1180, 650)

    # Single clean vertical dashed divider
    svg.dashed_divider(538, 38, 538, 616)

    # --- LEFT HALF: M5 SimBa (ICLR 2025) ---
    svg.section_title(38, 46, "M5: SimBa", "Lee et al. (ICLR 2025) · Pre-LN Euclidean Residual")

    svg.node(88, 92, 232, 52, "CoordSpatial", "width = 256", fill=C["blue"])
    svg.arrow(204, 146, 204, 174)

    # Borderless gray pill for 2x SimBa Block
    svg.gray_pill(56, 178, 296, 336, rx=16)
    svg.label(284, 198, "2× SimBa Block", fs=12.2, font=SANS, color=C["muted"], bold=True)

    svg.node(122, 218, 164, 42, "LayerNorm", fill=C["white"], fs=14.5, shadow=False)
    svg.node(122, 282, 164, 46, "Linear · ReLU", "256 → 512", fill=C["yellow"], fs=14.5, shadow=False)
    svg.node(122, 350, 164, 46, "Linear", "512 → 256", fill=C["yellow"], fs=14.5, shadow=False)
    svg.op_circle(204, 456, 17, "+", fill=C["white"], stroke=C["stroke"], fs=18)

    svg.arrow(204, 262, 204, 280)
    svg.arrow(204, 330, 204, 348)
    svg.arrow(204, 398, 204, 437)

    # Signature smooth sweeping Bezier skip arc clearing top-left corner of LayerNorm with wide margin!
    svg.curve("M 204,166 C 84,166 78,198 78,314 C 78,430 92,456 185,456", color=C["blue_dark"], marker="arr-blue", sw=1.8)
    svg.label(66, 315, "x", fs=16.5, color=C["blue_dark"], italic=True, bold=True)
    svg.label(268, 456, "x + f(x)", fs=14.5, color=C["ink"], italic=True)

    # Output Readout
    svg.node(88, 550, 232, 54, "LN → Linear → LN · ReLU", "256 → 128", fill=C["green"])
    svg.arrow(204, 475, 204, 548)

    # Minimal clean Euclidean Norm Drift visual floating on right of Left panel
    ox, oy = 442, 334
    for r in (24, 48, 72):
        svg.add(f'<circle cx="{ox}" cy="{oy}" r="{r}" fill="none" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="4,3"/>')
    svg.arrow(ox, oy, ox + 22, oy - 12, color=C["red"], marker="arr-red", sw=1.6)
    svg.arrow(ox + 22, oy - 12, ox + 46, oy - 34, color=C["red"], marker="arr-red", sw=1.6)
    svg.arrow(ox + 46, oy - 34, ox + 66, oy - 62, color=C["red"], marker="arr-red", sw=1.8)
    svg.label(ox, oy - 96, f"Euclidean {m_sup('ℝ', '256', italic_base=False)}", fs=14, color=C["red"], bold=True)
    svg.label(ox, oy + 96, "‖x‖, ‖W‖ ↑ over long RL", fs=12.2, font=SANS, color=C["red"], bold=True)
    svg.label(ox, oy + 114, "(risks plasticity loss)", fs=11.5, font=SANS, color=C["muted"])

    # --- RIGHT HALF: M15 SimBaV2 (ICML 2025 Spotlight) ---
    svg.section_title(564, 46, "M15: SimBaV2", "Lee et al. (ICML 2025 Spotlight) · Hyperspherical Normalization + LERP")

    svg.node(618, 92, 224, 52, "CoordSpatial + Embed", f"L2Norm({m_sub('W','emb',italic_sub=False)} {m_sub('x','0')}) ∈ S²⁵⁵", fill=C["blue"])
    svg.arrow(730, 146, 730, 174)

    # Borderless gray pill for 3x SimBaV2 Block (wide left channel so x ∈ S^255 never touches curve!)
    svg.gray_pill(562, 178, 310, 336, rx=16)
    svg.label(800, 198, "3× SimBaV2 Block", fs=12.2, font=SANS, color=C["muted"], bold=True)

    svg.node(654, 218, 166, 46, "Linear ⊙ scale · ReLU", "256 → 512 (no bias)", fill=C["yellow"], fs=13.5, shadow=False)
    svg.node(654, 286, 166, 44, "Linear", "512 → 256 (no bias)", fill=C["yellow"], fs=14.2, shadow=False)
    svg.chip(672, 352, 130, 32, f"L2Norm → {m_sup('h ∈ S', '255')}", italic=False, fill=C["white"], fs=13.2)
    svg.node(642, 412, 190, 72, "Spherical LERP", "L2Norm((1−α)x + αh)", fill=C["teal"], title_color=C["teal_dark"], sub_color=C["ink"], fs=15, shadow=False)

    svg.arrow(736, 266, 736, 284)
    svg.arrow(736, 332, 736, 350)
    svg.arrow(736, 386, 736, 410)

    # Graceful left Bezier skip arc clearing top-left corner of Linear with generous margin!
    svg.curve("M 730,166 C 618,166 612,200 612,318 C 612,426 614,448 640,448", color=C["blue_dark"], marker="arr-blue", sw=1.8)
    svg.label(582, 315, m_sup("x ∈ S", "255"), fs=13.0, color=C["blue_dark"], italic=True, bold=True)

    # Output Readout (mirrors 256 -> 128 on left panel!)
    svg.node(618, 550, 224, 54, "Scaled Readout (256→128)", f"L2Norm({m_sub('W','out',italic_sub=False)} {m_sub('h','3')}) ⊙ {m_sub('s','out',italic_sub=False)}", fill=C["green"], fs=14.2)
    svg.arrow(730, 486, 730, 548)

    # Right Hero Column: Photorealistic SVG 3D Hypersphere S^{255} + Weight Projection Arcs!
    svg.hypersphere_3d(1026, 262, 100)

    svg.node(
        926, 444, 226, 76,
        "Weight Projection",
        f"{m_sub('W','i')} ← {m_sub('W','i')} / ‖{m_sub('W','i')}‖₂  (row-wise)",
        fill=C["rose"],
        title_color="#7A1C1C",
        sub_color=C["ink"],
        fs=15,
    )
    svg.label(1039, 536, "post-step: embed, fc1, fc2, out_proj", fs=11.3, font=SANS, color=C["muted"])
    svg.label(1039, 556, "bounds norms & sustains plasticity", fs=11.2, font=SANS, color=C["red"], italic=True)

    # Smooth curved rose dashed arcs from Weight Projection cleanly to ALL 4 linear weight blocks!
    svg.curve("M 924,482 C 888,482 898,118 844,118", color=C["red"], marker="arr-red", sw=1.4, dash="5,4")
    svg.curve("M 924,482 C 892,482 894,241 822,241", color=C["red"], marker="arr-red", sw=1.4, dash="5,4")
    svg.curve("M 924,482 C 892,482 894,308 822,308", color=C["red"], marker="arr-red", sw=1.4, dash="5,4")
    svg.curve("M 924,482 C 896,482 900,577 844,577", color=C["red"], marker="arr-red", sw=1.4, dash="5,4")

    svg.save(out_dir / "arch03_simba_vs_simbav2")


# =============================================================================
# 4. arch04_drc_planning_and_gru (DRC T=5 Wavefront + M17 Recurrent DRC-GRU)
# =============================================================================


def build_arch04(out_dir: Path):
    svg = SVGCanvas(1180, 686)

    # --- TOP: DRC Planning (T = 5) ---
    svg.section_title(38, 40, "DRC Iterative Planning (T = 5)", "M9 / M10 / M14 · Weight-tied gated conv planning (Bush et al., ICLR'25 Oral)")

    svg.mini_maze(44, 114, 82, mode="full", show_coords=True)
    svg.chip(54, 224, 62, 32, m_sub("o", "vec"), fs=14.5)
    svg.node(162, 126, 102, 56, "in_proj", "Conv3×3 · 48", fill=C["blue"])
    svg.chip(292, 136, 44, 36, m_sub("x", "0"), fs=16)
    svg.arrow(128, 154, 160, 154)
    svg.arrow(266, 154, 290, 154)

    # Weight-tied Planning Cell inside borderless soft-gray pill (extra bottom margin for explicit h^(t-1) identity skip!)
    svg.gray_pill(368, 100, 412, 146, rx=16)
    svg.chip(384, 144, 72, 40, f"[{m_sup('h', '(t−1)')}, {m_sub('x', '0')}]", italic=False, fs=13)
    svg.node(492, 110, 128, 44, "Plan Conv", "3×3 · GN · 3×3", fill=C["yellow"], fs=14.0, shadow=False)
    svg.node(492, 166, 128, 44, "Sigmoid Gate", f"1×1 → {m_sup('g', '(t)')}", fill=C["lavender"], fs=13.8, shadow=False)

    svg.op_circle(658, 160, 14, "⊙", fill=C["white"], fs=14)
    svg.op_circle(706, 160, 14, "+", fill=C["white"], fs=16)
    svg.chip(734, 142, 38, 36, m_sup("h", "(t)"), fs=15)

    svg.arrow(338, 154, 382, 164)
    svg.curve("M 458,158 C 474,158 474,132 490,132")
    svg.curve("M 458,168 C 474,168 474,188 490,188")
    svg.curve("M 622,132 C 640,132 646,146 652,148")
    svg.curve("M 622,188 C 640,188 646,174 652,172")
    svg.arrow(674, 160, 690, 160)
    svg.arrow(722, 160, 732, 160)
    # EXPLICIT identity residual skip h^(t-1) -> '+' (state = state + g * upd)!
    svg.curve("M 420,186 C 420,232 468,232 560,232 C 656,232 706,232 706,176", color=C["stroke"], sw=1.45)
    svg.pill_label(558, 232, m_sup("h", "(t−1)"), fs=11.5, color=C["ink"], w_est=42)

    # Signature Sweeping Top Recurrence Arc (T = 5 ticks, shared θ) cleanly BELOW subtitle!
    svg.curve("M 753,140 C 753,80 420,80 420,142", color=C["blue_dark"], marker="arr-blue", sw=1.8, dash="6,4")
    svg.pill_label(586, 84, f"repeat t = 1 … 5  (shared θ, {m_sup('h', '(0)')} = {m_sub('x', '0')})", fs=12.0, color=C["blue_dark"])

    # 3 Concrete Mini-Maze Receptive Field Wavefronts cleanly below planning cell!
    for gx, md, glbl in ((408, "wave0", "t = 0"), (534, "wave2", "t = 2"), (660, "wave5", "t = 5  (full 9×9)")):
        svg.mini_maze(gx, 256, 54, mode=md)
        svg.label(gx + 27, 322, glbl, fs=11.3, font=SANS, color=C["blue_dark"], bold=True)
    svg.arrow(470, 283, 526, 283, color=C["blue_dark"], marker="arr-blue", sw=1.5)
    svg.arrow(596, 283, 652, 283, color=C["blue_dark"], marker="arr-blue", sw=1.5)

    # Right: Readout Gray Pill -> LN Fusion
    svg.gray_pill(844, 96, 152, 164, rx=14)
    svg.chip(856, 106, 128, 30, "3×3 Pool (144)", italic=False, fill=C["blue"], fs=12.2)
    svg.chip(856, 144, 128, 30, "Center (108)", italic=False, fill=C["lavender"], fs=12.2)
    svg.chip(856, 182, 128, 30, "Max (48)", italic=False, fill=C["teal"], fs=12.2)
    svg.chip(856, 220, 128, 30, "Vec SimBa (64)", italic=False, fill=C["green"], fs=12.2)

    svg.curve("M 774,160 C 814,160 816,121 854,121")
    svg.arrow(774, 160, 854, 159)
    svg.curve("M 774,160 C 814,160 816,197 854,197")
    svg.pill_label(808, 114, "ReLU", fs=10.5, font=SANS, color=C["muted"], italic=False, bold=True)
    # Connect o_vec cleanly along the lower whitespace channel (y=338, well below t=5 label at y=322!) into Vec SimBa (64)!
    svg.curve("M 118,240 C 310,240 318,338 420,338 C 690,338 790,338 816,268 C 826,240 834,235 854,235", color=C["green_dark"], marker="arr-green", sw=1.35)

    svg.node(1030, 144, 116, 66, "LN Fusion", "364 → 128", fill=C["green"])
    svg.arrow(998, 177, 1028, 177)

    # --- SINGLE HORIZONTAL DASHED DIVIDER ---
    svg.dashed_divider(38, 354, 1142, 354)

    # --- BOTTOM: M17 Recurrent DRC-GRU (Decoupled + Truncated BPTT L=32, generous headroom above GRU loop!) ---
    svg.section_title(38, 386, "M17: Recurrent DRC-GRU", "Decoupled Actor & Critic GRU streams · Truncated BPTT (L = 32) · Hidden-state resets")

    dy = 24  # Clean downward shift for generous clearance below M17 subtitle!
    # Left: BPTT Sequence Pill
    svg.gray_pill(44, 424 + dy, 104, 190, rx=14)
    svg.chip(56, 438 + dy, 80, 32, m_sub("o", "t"), fs=15)
    svg.chip(56, 480 + dy, 80, 32, m_sub("o", "t+1"), fs=15)
    svg.label(96, 528 + dy, "···", fs=16, font=SANS, color=C["muted"], bold=True)
    svg.chip(56, 544 + dy, 80, 32, m_sub("o", "t+31"), fs=14.5)
    svg.label(96, 598 + dy, "L = 32 chunks", fs=11, font=SANS, color=C["muted"], bold=True)

    # Upper Row: Actor Recurrent Stream (direct DRC -> GRU -> SPO, reset STRICTLY on hidden loop!)
    svg.node(196, 434 + dy, 126, 56, "DRC Encoder", "Actor (T = 5)", fill=C["yellow"])
    svg.node(372, 434 + dy, 126, 56, f"GRU<tspan dy='4' font-size='70%' font-style='italic'>π</tspan>", "hidden 128", fill=C["yellow"])
    svg.node(548, 434 + dy, 152, 56, "Policy + SPO", "Unimix 1% · ε=0.2", fill=C["yellow"])
    svg.arrow(324, 462 + dy, 370, 462 + dy)
    svg.arrow(500, 462 + dy, 546, 462 + dy)

    # Smooth TOP recurrent hidden-state loop passing through red ⊙ (1 - d_t)!
    svg.curve(f"M 464,{432+dy} C 464,{394+dy} 406,{394+dy} 406,{432+dy}", color=C["stroke"], sw=1.55)
    svg.op_circle(435, 403 + dy, 11, "⊙", fill="#FEF2F2", stroke=C["red"], color=C["red"], fs=12)
    svg.label(486, 403 + dy, f"{m_sub('h','π')} ⊙ (1−{m_sub('d','t')})", fs=12, color=C["red"], italic=True, anchor="start")

    # Lower Row: Critic Recurrent Stream (direct DRC -> GRU -> HL-Gauss, reset STRICTLY on hidden loop!)
    svg.node(196, 536 + dy, 126, 56, "DRC Encoder", "Critic (T = 5)", fill=C["rose"])
    svg.node(372, 536 + dy, 126, 56, f"GRU<tspan dy='4' font-size='70%' font-style='italic'>V</tspan>", "hidden 128", fill=C["rose"])
    svg.node(548, 536 + dy, 152, 56, "HL-Gauss Critic", "51 Symlog Bins", fill=C["rose"])
    svg.arrow(324, 564 + dy, 370, 564 + dy)
    svg.arrow(500, 564 + dy, 546, 564 + dy)

    # Smooth BOTTOM recurrent hidden-state loop passing through red ⊙ (1 - d_t)!
    svg.curve(f"M 464,{594+dy} C 464,{632+dy} 406,{632+dy} 406,{594+dy}", color=C["stroke"], sw=1.55)
    svg.op_circle(435, 623 + dy, 11, "⊙", fill="#FEF2F2", stroke=C["red"], color=C["red"], fs=12)
    svg.label(486, 623 + dy, f"{m_sub('h','V')} ⊙ (1−{m_sub('d','t')})", fs=12, color=C["red"], italic=True, anchor="start")

    # Connect BPTT chunks into both encoders cleanly
    svg.curve(f"M 150,{518+dy} C 174,{518+dy} 174,{462+dy} 194,{462+dy}")
    svg.curve(f"M 150,{518+dy} C 174,{518+dy} 174,{564+dy} 194,{564+dy}")

    # Right-Top: 8-State Recurrent D4-TTA fed strictly by Actor Policy!
    svg.gray_pill(756, 408 + dy, 130, 100, rx=14)
    svg.chip(768, 418 + dy, 106, 26, f"{m_sub('g','1')}·o  …  {m_sub('g','8')}·o", fs=12.5)
    svg.node(768, 452 + dy, 106, 44, "8-State TTA", "Eval only", fill=C["blue"], fs=13.2, shadow=False)
    svg.arrow(702, 462 + dy, 766, 474 + dy, color=C["blue_dark"], marker="arr-blue")

    svg.node(922, 434 + dy, 106, 56, f"Avg {m_sub('π', 'θ')}", "Inverse D₄", fill=C["blue"])
    svg.arrow(876, 474 + dy, 920, 462 + dy, color=C["blue_dark"], marker="arr-blue")
    svg.chip(1060, 444 + dy, 42, 36, m_sup("a", "*"), fs=16.5)
    svg.arrow(1030, 462 + dy, 1058, 462 + dy)

    # Right-Bottom: Episode-Consistent D4 ExIt-SIL training BOTH Actor & Critic!
    svg.node(764, 536 + dy, 264, 60, "Episode-Consistent D₄ ExIt-SIL", "Single g ∈ D₄ per winning trajectory (≤96 steps)", fill=C["green"], title_color=C["green_dark"], fs=14.2)
    svg.curve(f"M 762,{566+dy} C 734,{566+dy} 734,{566+dy} 702,{566+dy}", color=C["red"], marker="arr-red", sw=1.55, dash="5,4")
    svg.curve(f"M 762,{554+dy} C 724,{554+dy} 736,{480+dy} 702,{480+dy}", color=C["red"], marker="arr-red", sw=1.55, dash="5,4")
    svg.pill_label(732, 520 + dy, f"∇{m_sub('L','SIL',italic_sub=False)}", fs=11.8, color=C["red"])

    svg.save(out_dir / "arch04_drc_planning_and_gru")


# =============================================================================
# 5. arch05_sota_spo_hlgauss_exitsil (HERO DeepSeekMath M14 SOTA Pure RL!)
# =============================================================================


def build_arch05(out_dir: Path):
    svg = SVGCanvas(1240, 710)

    svg.section_title(
        40,
        44,
        "M14: SOTA Pure RL — SPO + HL-Gauss + D₄-8× ExIt-SIL + Polyak EMA",
        "100% Pure RL (zero external demonstrations) · Decoupled DRC (T = 5) Actor-Critic with exact dihedral equivariance",
        fs=20.5,
    )

    # --- TOP HERO FLOW (DeepSeekMath PPO/GRPO Rhythm!) ---
    svg.mini_maze(44, 152, 88, mode="full")
    svg.node(42, 254, 134, 52, "MazeEnv × 8", "ZPD · BeBold · D₄ · FS4", fill=C["green"], fs=14.2, sub_fs=10.8)

    svg.chip(198, 176, 44, 38, m_sub("o", "t"), fs=17)
    svg.chip(198, 230, 44, 34, m_sub("m", "t"), fill=C["green"], fs=15.5)
    svg.label(220, 276, "Mask", fs=10.5, font=SANS, color=C["green_dark"], bold=True)
    svg.arrow(134, 195, 196, 195)
    svg.curve("M 178,280 C 188,280 188,247 196,247", color=C["green_dark"], marker="arr-green")

    # Stacked Trained Models
    svg.node(296, 138, 158, 66, "Policy Model", "DRC (T=5) · Unimix 1%", fill=C["yellow"], bold=True)
    svg.node(296, 250, 158, 66, "HL-Gauss Critic", "DRC (T=5) · 51 Bins", fill=C["rose"], bold=True)

    svg.curve("M 244,195 C 270,195 270,171 294,171")
    svg.curve("M 244,195 C 270,195 270,283 294,283")
    svg.curve("M 244,247 C 268,247 268,184 294,184", color=C["green_dark"], marker="arr-green", sw=1.35)

    svg.mini_hlgauss(500, 242, 146, 82)
    svg.arrow(456, 283, 498, 283)

    svg.chip(514, 152, 44, 38, m_sub("a", "t"), fs=17)
    svg.arrow(456, 171, 512, 171)

    svg.chip(596, 152, 44, 38, m_sub("r", "t"), fs=17)
    svg.arrow(560, 171, 594, 171)

    svg.chip(680, 264, 44, 38, m_sub("v", "t"), fs=17)
    svg.arrow(648, 283, 678, 283)

    svg.node(764, 196, 92, 60, "GAE", "γ=0.99, λ=0.95", fill=C["white"], fs=16.5, bold=True)
    svg.curve("M 642,171 C 714,171 724,216 762,216")
    svg.curve("M 726,283 C 744,283 746,240 762,240")

    svg.chip(890, 206, 48, 40, m_sub("Â", "t"), fs=17.5)
    svg.arrow(858, 226, 888, 226)

    # SIGNATURE SWEEPING TOP BEZIER SPO UPDATE ARC (cleanly raised with J_SPO = !)
    svg.curve("M 914,204 C 914,76 375,76 375,136", color=C["stroke"], sw=1.85)
    svg.label(
        644,
        85,
        f"{m_sub('J','SPO',italic_sub=False)} = {m_sub('r','t')}{m_sub('Â','t')} − (|{m_sub('Â','t')}| / 2ε)({m_sub('r','t')}−1)²  +  0.02 H(π)",
        fs=14,
        color=C["blue_dark"],
        bold=True,
    )

    # Lower Bezier return arc from GAE back into HL-Gauss Critic (label shifted cleanly RIGHT of x=478 ∇L_SIL wire!)
    svg.curve("M 810,258 C 810,352 382,352 382,318", color=C["red"], marker="arr-red", sw=1.65, dash="5,4")
    svg.label(692, 368, f"HL-Gauss Cross-Entropy on symlog({m_sub('G','t')})  ·  AdamW + Cosine LR", fs=12.4, color=C["red"], italic=True, bold=True)

    # --- SINGLE CRISP HORIZONTAL DASHED DIVIDER ---
    svg.dashed_divider(40, 396, 1054, 396)

    # --- BOTTOM-LEFT: 100% Pure-RL D4-8x ExIt-SIL Self-Distillation (ZERO crossings with title!) ---
    svg.label(142, 426, "D₄-8× ExIt-SIL (Pure RL · Zero Demos)", fs=14.2, font=SERIF, color=C["ink"], bold=True, anchor="start")

    svg.node(44, 504, 154, 68, "Shortest-Win\nArchive", fill=C["green"], title_color=C["green_dark"], fs=14.5, bold=True)
    svg.label(121, 590, "agent's own train wins", fs=11.5, font=SANS, color=C["muted"])
    # Clean green curve staying LEFT (x=86) well clear of title starting at x=142!
    svg.curve("M 82,308 C 82,400 88,434 94,502", color=C["green_dark"], marker="arr-green", sw=1.55)
    svg.pill_label(106, 466, "wins", fs=11.8, color=C["green_dark"], w_est=38)

    # Gray grouping pill [g_1, ..., g_8]
    svg.gray_pill(238, 456, 112, 166, rx=14)
    svg.chip(252, 468, 84, 30, f"{m_sub('g','1')} (0°)", fs=13)
    svg.chip(252, 506, 84, 30, f"{m_sub('g','2')} (90°)", fs=13)
    svg.label(294, 552, "···", fs=15, font=SANS, color=C["muted"], bold=True)
    svg.chip(252, 568, 84, 30, f"{m_sub('g','8')} (flip)", fs=13)
    svg.label(294, 638, "On-GPU D₄ 8× · L²·²", fs=11.2, font=SANS, color=C["muted"])
    svg.arrow(200, 538, 236, 538)

    svg.node(392, 504, 174, 68, "ExIt-SIL Loss", f"−log π(a*|s) + 0.2 {m_sub('L','HLG',italic_sub=False)}", fill=C["lavender"], title_color=C["purple_dark"], fs=14.6, bold=True)
    svg.arrow(352, 538, 390, 538)

    # De-tangled ∇L_SIL arcs: Critic branch hits bottom of Critic (x=422); Policy branch climbs cleanly through the 44px open alley (x=478) into Policy bottom-right (x=440) — ZERO crossing of o_t or m_t!
    svg.curve("M 479,502 C 479,436 422,402 422,318", color=C["red"], marker="arr-red", sw=1.6, dash="5,4")
    svg.curve("M 479,502 C 479,388 478,246 476,226 C 474,210 462,206 446,206", color=C["red"], marker="arr-red", sw=1.5, dash="5,4")
    svg.pill_label(478, 456, f"∇{m_sub('L','SIL',italic_sub=False)}", fs=12.4, color=C["red"], w_est=42)

    # --- BOTTOM-RIGHT: Polyak EMA & 8-Fold D4-TTA Equivariant Inference ---
    svg.label(638, 426, "Polyak EMA & 8-Fold D₄-TTA Inference", fs=14.2, font=SERIF, color=C["ink"], bold=True, anchor="start")

    svg.node(638, 504, 136, 68, "EMA Policy", f"0.92 {m_sub('θ','EMA',italic_sub=False)} + 0.08 θ", fill=C["blue"], title_color=C["blue_dark"], fs=14.5, bold=True)
    # Dashed blue EMA copy arc widened cleanly OVER & RIGHT of Â_t (x=1010, y clear of Â_t top border!)
    svg.curve(
        "M 456,154 C 600,104 1010,100 1010,256 C 1010,378 1010,452 742,466 C 712,468 706,478 706,502",
        color=C["blue_dark"],
        marker="arr-blue",
        sw=1.45,
        dash="5,4",
    )
    svg.pill_label(1010, 336, f"EMA {m_sup('θ','*')}", fs=12.2, color=C["blue_dark"], w_est=62)

    svg.gray_pill(810, 456, 114, 166, rx=14)
    svg.chip(824, 468, 86, 30, f"{m_sub('g','1')}·{m_sub('o','t')}", fs=13)
    svg.chip(824, 506, 86, 30, f"{m_sub('g','2')}·{m_sub('o','t')}", fs=13)
    svg.label(867, 552, "···", fs=15, font=SANS, color=C["muted"], bold=True)
    svg.chip(824, 568, 86, 30, f"{m_sub('g','8')}·{m_sub('o','t')}", fs=13)
    svg.label(867, 638, "8-Fold D₄-TTA", fs=11.5, font=SANS, color=C["muted"])
    svg.arrow(776, 538, 808, 538, color=C["blue_dark"], marker="arr-blue")

    svg.node(960, 504, 114, 68, "Inverse Avg", "⅛ Σ g⁻¹π(g·o)", fill=C["blue"], fs=14.0)
    svg.arrow(926, 538, 958, 538)

    svg.chip(1110, 518, 46, 40, m_sup("a", "*"), fs=17.5)
    svg.arrow(1076, 538, 1108, 538)

    # Right-side DeepSeekMath Legend Pill
    svg.legend_pill(
        1088,
        118,
        [
            ("Trained\nPolicy", C["yellow"]),
            ("Critic /\nLoss", C["rose"]),
            ("EMA /\nFrozen", C["blue"]),
            ("Env /\nArchive", C["green"]),
        ],
        w=122,
        item_h=42,
        gap=10,
    )

    svg.save(out_dir / "arch05_sota_spo_hlgauss_exitsil")


# =============================================================================
# 6. arch06_sota_pqn_btr_pipeline (HERO DeepSeekMath M16 PQN + BTR Value TD!)
# =============================================================================


def build_arch06(out_dir: Path):
    svg = SVGCanvas(1240, 700)

    svg.section_title(
        40,
        44,
        "M16: SOTA Value-Based TD — PQN + BTR Munchausen + SpectralDRC",
        "Parallelised online Q(λ) (ICLR'25) + Munchausen soft-TD (ICML'25) + 51-bin HL-Gauss Q-head + D₄-8× ExIt-Q",
        fs=20.5,
    )
    svg.badge(888, 22, 316, 30, "No Target Network  ·  No Replay Buffer", fill=C["teal"], stroke=C["teal_dark"], color=C["teal_dark"], fs=12.4)

    # --- TOP HERO FLOW (Value-Based Online TD! Shifted +14px for generous clearance below red TD arc) ---
    svg.mini_maze(44, 180, 86, mode="full")
    svg.node(42, 280, 140, 54, "16 Parallel Envs", "64 steps · ZPD · D₄ · FS4", fill=C["green"], fs=14.2, sub_fs=10.8)

    svg.chip(206, 204, 46, 38, m_sub("o", "t"), fs=17)
    svg.chip(206, 258, 46, 34, m_sub("m", "t"), fill=C["green"], fs=15.5)
    svg.arrow(132, 223, 204, 223)
    svg.curve("M 184,307 C 196,307 196,275 204,275", color=C["green_dark"], marker="arr-green")

    # Center Hero: SpectralDRC + 51-bin HL-Gauss Q-Head + 10x51 heatmap
    svg.node(296, 196, 154, 72, f"SpectralDRC {m_sub('Q','θ')}", "T=5 · SpectralNorm + LN", fill=C["yellow"], bold=True)
    svg.mini_q_heatmap(482, 192, 146, 80)
    svg.arrow(254, 223, 294, 223)
    svg.curve("M 254,275 C 274,275 274,248 294,248", color=C["green_dark"], marker="arr-green", sw=1.35)
    svg.arrow(452, 232, 480, 232)

    svg.chip(660, 213, 62, 38, "Q(s, a)", fs=14.5)
    svg.arrow(630, 232, 658, 232)

    # Right Soft-TD Branch: Harmonized sky-blue for Soft Policy / Bootstrap / Eval (4 distinct legend fills!)
    svg.node(760, 168, 128, 54, f"Boltzmann {m_sub('π','τ')}", "masked · τ = 0.05", fill=C["blue"], fs=14.5)
    svg.node(760, 256, 128, 54, f"Soft Value {m_sub('V','soft')}", "Σ π(Q − τ log π)", fill=C["blue"], fs=14.0)
    svg.curve("M 724,232 C 742,232 742,195 758,195")
    svg.curve("M 724,232 C 742,232 742,283 758,283")

    # Munchausen Reward Augmentation ⊕ (wide generous white clearance below red top TD arc!)
    svg.op_circle(924, 195, 14, "⊕", fill=C["white"], fs=16)
    svg.arrow(890, 195, 908, 195)
    svg.label(924, 152, f"{m_sub('r','t')} + α·clip(τ log {m_sub('π','τ')})", fs=11.5, color=C["blue_dark"], italic=True, bold=True)
    svg.arrow(924, 164, 924, 179, color=C["blue_dark"], marker="arr-blue", sw=1.3)

    svg.node(968, 214, 96, 62, "Online Q(λ)", "λ=0.85, γ=0.99", fill=C["white"], fs=14.5, bold=True)
    svg.curve("M 939,195 C 956,195 956,234 966,234")
    svg.curve("M 890,283 C 942,283 948,260 966,260")

    svg.chip(1096, 225, 48, 40, m_subsup("G", "t", "λ"), fs=16.5)
    svg.arrow(1066, 245, 1094, 245)

    # SIGNATURE SWEEPING TOP BEZIER TD UPDATE ARC (lifted cleanly with ~26px breathing room above Munchausen!)
    svg.curve("M 1120,223 C 1120,82 373,82 373,194", color=C["red"], marker="arr-red", sw=1.85)
    svg.label(
        742,
        92,
        f"HL-Gauss TD Loss:  {m_sub('L','HLG',italic_sub=False)}(z({m_sub('s','t')},{m_sub('a','t')}), {m_subsup('G','t','λ')})  ·  4 Online Epochs · AdamW",
        fs=13.5,
        color=C["red"],
        bold=True,
    )

    # --- SINGLE HORIZONTAL DASHED DIVIDER ---
    svg.dashed_divider(40, 402, 1054, 402)

    # --- BOTTOM: Pure-RL D4-8x ExIt-Q Large-Margin Self-Anchoring ---
    svg.label(142, 430, "Pure-RL D₄-8× ExIt-Q (Zero External Demos)", fs=14.2, font=SERIF, color=C["ink"], bold=True, anchor="start")

    svg.node(44, 502, 154, 68, "Shortest-Win\nArchive", fill=C["green"], title_color=C["green_dark"], fs=14.5, bold=True)
    svg.label(121, 590, "min (steps, −return)", fs=11.5, font=SANS, color=C["muted"])
    svg.curve("M 86,336 C 86,412 90,442 94,500", color=C["green_dark"], marker="arr-green", sw=1.55)
    svg.pill_label(106, 466, "wins", fs=11.8, color=C["green_dark"], w_est=38)

    # Borderless gray pill [g_1, ..., g_8]
    svg.gray_pill(238, 454, 112, 166, rx=14)
    svg.chip(252, 466, 84, 30, f"{m_sub('g','1')} (0°)", fs=13)
    svg.chip(252, 504, 84, 30, f"{m_sub('g','2')} (90°)", fs=13)
    svg.label(294, 550, "···", fs=15, font=SANS, color=C["muted"], bold=True)
    svg.chip(252, 566, 84, 30, f"{m_sub('g','8')} (flip)", fs=13)
    svg.label(294, 636, "On-GPU D₄ 8× · L²·²", fs=11.2, font=SANS, color=C["muted"])
    svg.arrow(200, 536, 236, 536)

    # Dual ExIt-Q Margin Loss Card (exact a ≠ a* condition!)
    svg.node(
        390,
        492,
        322,
        88,
        "ExIt-Q Large-Margin Loss",
        f"0.4 {m_sub('L','HLG',italic_sub=False)}(a*, {m_sub('G','t')}) + 0.35 [{m_sub('max','a≠a*',italic_base=False)}(Q(a)+0.8) − Q(a*)]₊",
        fill=C["rose"],
        title_color="#7A1C1C",
        sub_color=C["ink"],
        fs=15,
        sub_fs=11.4,
        bold=True,
    )
    svg.arrow(352, 536, 388, 536)

    # Smooth curved rose gradient arc back UP into SpectralDRC Q_θ with white halo pill!
    svg.curve("M 551,490 C 551,342 373,352 373,270", color=C["red"], marker="arr-red", sw=1.7, dash="5,4")
    svg.pill_label(498, 376, f"∇{m_sub('L','ExIt-Q',italic_sub=False)}", fs=12.4, color=C["red"], w_est=58)

    # Inference Box on Bottom-Right
    svg.node(756, 502, 266, 68, "Equivariant Evaluation", "Masked argmax Q(s, a) + 8-Fold D₄-TTA", fill=C["blue"], title_color=C["blue_dark"], fs=14.5, bold=True)
    svg.curve("M 691,253 C 691,362 889,362 889,500", color=C["blue_dark"], marker="arr-blue", sw=1.45, dash="5,4")
    svg.pill_label(798, 376, "eval Q", fs=12.0, color=C["blue_dark"], w_est=48)

    # Right-side DeepSeekMath Legend Pill — 4 distinct fills = 4 clean items!
    svg.legend_pill(
        1088,
        388,
        [
            ("Trained\nQ-Net", C["yellow"]),
            ("TD / Loss\nTargets", C["rose"]),
            ("Soft Policy\n& Eval", C["blue"]),
            ("Env /\nArchive", C["green"]),
        ],
        w=122,
        item_h=42,
        gap=10,
    )

    svg.save(out_dir / "arch06_sota_pqn_btr_pipeline")


# =============================================================================
# 7. arch07_bc_rl_and_curricula (Worked-Example Floating Header Cards + 6 Curricula!)
# =============================================================================


def build_arch07(out_dir: Path):
    svg = SVGCanvas(1220, 710)

    # --- TOP HALF: M10b Concrete Worked-Example Floating-Tab Cards ---
    svg.section_title(40, 44, "M10b: Train-Only D₄-8× BC → MaskablePPO RL", "Strict zero-leakage layout-disjoint split (720 train / 90 val / 90 test + 540 fresh unseen maps)", fs=20)

    # Card 1: Train Split Only
    svg.tab_card(42, 108, 250, 206, "Train Split Only (720/900)", C["tab_green"], tab_w=204)
    svg.mini_maze(62, 134, 96, mode="path")
    svg.label(224, 152, "BFS Witness", fs=13.5, font=SERIF, color=C["ink"], bold=True)
    svg.label(224, 172, "80 maps / level", fs=11.5, font=SANS, color=C["muted"])
    svg.label(224, 198, "× 8 D₄ folds", fs=12.5, font=SANS, color=C["green_dark"], bold=True)
    svg.label(224, 218, "5,760 paths", fs=12.2, font=SANS, color=C["green_dark"], bold=True)
    svg.badge(58, 268, 218, 28, "Only split read during BC & RL", fill=C["green"], stroke=C["green_dark"], color=C["green_dark"], fs=11.2)

    # Card 2: Phase 1 Behavioral Cloning
    svg.tab_card(338, 108, 254, 206, "Phase 1: Masked BC", C["tab_blue"], tab_w=178)
    svg.node(364, 138, 202, 52, "DRC (T=5) · Decoupled", "FS4 · 20 epochs · AdamW", fill=C["yellow"], fs=14.0, shadow=False)
    svg.label(465, 212, f"{m_sub('L','BC',italic_sub=False)} = −E [ log {m_sub('π','θ')}(a | o, m) ]", fs=14.0, color=C["ink"], italic=True)
    svg.add(f'<rect x="364" y="250" width="202" height="44" rx="8" fill="#FFF8EB" stroke="{C["orange"]}" stroke-width="1.6"/>')
    svg.label(465, 265, "BC-Only Eval", fs=11.2, font=SANS, color=C["orange"], bold=True)
    svg.label(465, 283, "96.7% Test · 93.3% BSP", fs=12.2, font=SANS, color=C["ink"], bold=True)

    # Card 3: Phase 2 MaskablePPO RL (Decoupled DRC T=5 matching Phase 1!)
    svg.tab_card(638, 108, 268, 206, "Phase 2: MaskablePPO RL", C["tab_rose"], tab_w=198)
    svg.node(664, 138, 216, 52, "Warm-Start Decoupled DRC", "Rehearsal F=9 · 2M steps · D₄", fill=C["yellow"], fs=13.5, shadow=False)
    svg.label(772, 212, "Fixes covariate shift & enemy dodging", fs=11.8, font=SANS, color=C["muted"])
    svg.add(f'<rect x="664" y="246" width="216" height="50" rx="8" fill="#FFF8EB" stroke="{C["orange"]}" stroke-width="1.8"/>')
    svg.label(772, 263, "98.5% ± 1.4% Test (peak 100%)", fs=12.0, font=SANS, color=C["ink"], bold=True)
    svg.label(772, 283, "98.8% BSP · 98.5% OOD · 0 Deaths", fs=11.4, font=SANS, color=C["green_dark"], bold=True)

    svg.arrow(294, 210, 336, 210, sw=1.8)
    svg.arrow(594, 210, 636, 210, sw=1.8)

    # Vertical Red Dashed ZERO-LEAKAGE FIREWALL before Card 4!
    svg.add(f'<line x1="934" y1="86" x2="934" y2="338" stroke="{C["red"]}" stroke-width="2.2" stroke-dasharray="6,5"/>')
    svg.add(f'<rect x="920" y="138" width="28" height="122" rx="6" fill="#FEE2E2" stroke="{C["red"]}" stroke-width="1.1"/>')
    svg.add(
        f'<text x="934" y="199" font-family="{SANS}" font-size="10.2" font-weight="700" '
        f'fill="{C["red"]}" text-anchor="middle" dominant-baseline="middle" transform="rotate(-90 934 199)">ZERO LEAKAGE</text>'
    )

    # Card 4: Val & Held-Out Eval (clearly distinguishes Val select/WR from 630 untouched test maps!)
    svg.tab_card(966, 108, 214, 206, "Val & Held-Out Eval", C["tab_slate"], tab_w=172)
    svg.chip(982, 138, 182, 34, "Val (90 · select/WR)", italic=False, fill=C["yellow"], fs=11.8)
    svg.chip(982, 182, 182, 34, "maze_v1 Test (90/900)", italic=False, fill=C["rose"], fs=11.8)
    svg.chip(982, 226, 182, 34, "Unseen BSP (270)", italic=False, fill=C["blue"], fs=11.8)
    svg.chip(982, 268, 182, 32, "OOD Cave (270)", italic=False, fill=C["lavender"], fs=11.8)

    # Clean orange eval curve from bottom of Phase 2 Card (NOT from result box!) under firewall into Card 4!
    svg.curve("M 862,316 C 862,344 920,344 1002,344 C 1066,344 1073,334 1073,316", color=C["orange"], marker="arr-orange", sw=1.75)
    svg.pill_label(986, 344, "eval only", fs=11, font=SANS, color=C["orange"], italic=False, bold=True, w_est=62)

    # --- SINGLE HORIZONTAL DASHED DIVIDER ---
    svg.dashed_divider(40, 366, 1180, 366)

    # --- BOTTOM HALF: Airy 6-Curriculum Visual Strip (2-line left captions, ZERO bar overlap!) ---
    svg.section_title(40, 400, "Curriculum Taxonomy (L1–L9)", "Comparison of level sampling distributions P(L) across our 6 training curricula", fs=19.5)

    curricula = [
        (
            "1. Sequential",
            ("Fixed stage gate", "forgets L1–L3"),
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ["#E2E8F0"] * 4 + [C["red"]] + ["#E2E8F0"] * 4,
            4, "active",
            C["rose"],
        ),
        (
            "2. Mixed",
            ("Uniform P(l) = 1/9", "dilutes active frontier"),
            [1 / 9] * 9,
            ["#94A3B8"] * 9,
            None, "",
            C["pill"],
        ),
        (
            "3. ALP-GMM",
            ("CoRL'19 · KD-Tree", f"|R − {m_sub('R','nn',italic_sub=False)}| 5-comp GMM"),
            [0.05, 0.08, 0.14, 0.22, 0.20, 0.14, 0.09, 0.05, 0.03],
            ["#F5D08A" if i not in (3, 4) else "#D98A1A" for i in range(9)],
            3, "ALP",
            C["yellow"],
        ),
        (
            "4. Rehearsal",
            ("Frontier F + replay", "(1.05 − WR)² weighting"),
            [0.04, 0.05, 0.07, 0.10, 0.14, 0.60, 0.0, 0.0, 0.0],
            ["#A8C8F0"] * 5 + [C["blue_dark"]] + ["#E2E8F0"] * 3,
            5, "F",
            C["blue"],
        ),
        (
            "5. PLR",
            ("ICML'21 · L1 error", "rank + staleness mix"),
            [0.04, 0.05, 0.06, 0.08, 0.11, 0.15, 0.20, 0.17, 0.14],
            ["#D4BFE8"] * 5 + [C["purple_dark"]] * 4,
            6, "err",
            C["lavender"],
        ),
        (
            "6. ZPD-FullReach ★",
            ("Best Pure RL · F +", "replay + scout L7–L9"),
            [0.03, 0.04, 0.06, 0.09, 0.18, 0.40, 0.07, 0.07, 0.06],
            ["#A9D6A5"] * 5 + [C["green_dark"]] + [C["teal_dark"]] * 3,
            5, "F",
            C["green"],
        ),
    ]

    cw, ch = 362, 118
    gap_x, gap_y = 26, 20
    x0, y0 = 40, 438
    for idx, (title, (sub1, sub2), probs, cols, h_idx, h_lbl, hdr_fill) in enumerate(curricula):
        r, c = divmod(idx, 3)
        cx = x0 + c * (cw + gap_x)
        cy = y0 + r * (ch + gap_y)
        is_best = idx == 5
        if is_best:
            svg.add(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="13" fill="#F4FBF5" stroke="{C["green_dark"]}" stroke-width="1.5"/>')
        else:
            svg.gray_pill(cx, cy, cw, ch, rx=13)

        # Header chip top-left + concise 2-line caption completely confined to left 150px!
        svg.add(f'<rect x="{cx + 12}" y="{cy + 10}" width="144" height="24" rx="7" fill="{hdr_fill}" stroke="{C["stroke"]}" stroke-width="1.0"/>')
        svg.label(cx + 84, cy + 22.5, title, fs=12.4, font=SERIF, color=C["ink"], bold=True)
        svg.label(cx + 14, cy + 52, sub1, fs=11.0, font=SANS, color=C["ink"], anchor="start")
        svg.label(cx + 14, cy + 70, sub2, fs=10.8, font=SANS, color=C["muted"], anchor="start")

        # Mini 9-level vector histogram cleanly in right half (cx+174..cx+348)!
        bx, by_base, bw_tot, bh_max = cx + 174, cy + ch - 22, 174, 72
        max_p = max(probs) * 1.18
        bw = bw_tot / 9.0
        svg.add(f'<line x1="{bx}" y1="{by_base}" x2="{bx + bw_tot}" y2="{by_base}" stroke="{C["stroke"]}" stroke-width="1.0"/>')
        for i, (p, col) in enumerate(zip(probs, cols)):
            bh = max(2.0, (p / max_p) * bh_max)
            svg.add(
                f'<rect x="{bx + i*bw + 1.8:.1f}" y="{by_base - bh:.1f}" width="{bw - 3.6:.1f}" height="{bh:.1f}" '
                f'rx="2.2" fill="{col}" stroke="#475569" stroke-width="0.5"/>'
            )
            svg.label(bx + (i + 0.5) * bw, by_base + 11, str(i + 1), fs=9.5, font=SANS, color=C["muted"])
            if i == h_idx and h_lbl:
                svg.label(bx + (i + 0.5) * bw, by_base - bh - 7, h_lbl, fs=9.5, font=SANS, color=C["ink"], bold=True)
        if is_best:
            svg.label(bx + 7.5 * bw, by_base - 24, "scout", fs=9.2, font=SANS, color=C["teal_dark"], bold=True)

        svg.label(cx + 14, cy + ch - 18, "Sampling P(L1..L9) →", fs=9.8, font=SANS, color="#7A8290", anchor="start")

    svg.save(out_dir / "arch07_bc_rl_and_curricula")


# =============================================================================
# CLI Entry Point
# =============================================================================


def generate_all(out_dir: Path = DEFAULT_OUT_DIR) -> list[tuple[Path, Path]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = [
        ("arch01_baseline_vs_coordspatial", build_arch01),
        ("arch02_relational_mhsa_and_lstm", build_arch02),
        ("arch03_simba_vs_simbav2", build_arch03),
        ("arch04_drc_planning_and_gru", build_arch04),
        ("arch05_sota_spo_hlgauss_exitsil", build_arch05),
        ("arch06_sota_pqn_btr_pipeline", build_arch06),
        ("arch07_bc_rl_and_curricula", build_arch07),
    ]
    results = []
    for stem, fn in builders:
        fn(out_dir)
        svg_p = out_dir / f"{stem}.svg"
        png_p = out_dir / f"{stem}.png"
        im = Image.open(png_p)
        print(f"  Generated {png_p.name} ({im.size[0]}x{im.size[1]}) + {svg_p.name}")
        results.append((svg_p, png_p))
    return results


if __name__ == "__main__":
    generate_all()

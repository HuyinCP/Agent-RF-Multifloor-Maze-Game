"""Sprite loading, 47-tile wall autotiling, and cached pixel-art assets.

Assets are CC0 1.0 pixel art from 0x72's 16x16 DungeonTileset II (v1.7) and
Kenney's Pixel Platformer (key sprite). See ``assets/LICENSES.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mfm.env.tiles import Tile

CELL = 48
ASSETS_DIR = Path(__file__).resolve().parent / "assets"

# 47-tile Godot 3x3-minimal autotile bitmask -> (col, row) in atlas_walls_low-16x16.png.
# Bit layout: N=1, NE=2, E=4, SE=8, S=16, SW=32, W=64, NW=128
# (diagonal bits set only when both adjacent cardinals are walls).
WALL_AUTOTILE_MAP: dict[int, tuple[int, int]] = {
    0: (0, 3), 1: (0, 2), 4: (1, 3), 5: (1, 2), 7: (8, 3), 16: (0, 0),
    17: (0, 1), 20: (1, 0), 21: (1, 1), 23: (4, 2), 28: (8, 0), 29: (4, 1),
    31: (8, 1), 64: (3, 3), 65: (3, 2), 68: (2, 3), 69: (2, 2), 71: (5, 3),
    80: (3, 0), 81: (3, 1), 84: (2, 0), 85: (2, 1), 87: (7, 0), 92: (5, 0),
    93: (7, 3), 95: (8, 2), 112: (11, 0), 113: (7, 1), 116: (6, 0), 117: (4, 3),
    119: (9, 1), 124: (10, 0), 125: (9, 0), 127: (5, 1), 193: (11, 3), 197: (6, 3),
    199: (9, 3), 209: (7, 2), 213: (4, 0), 215: (10, 3), 221: (10, 2), 223: (5, 2),
    241: (11, 2), 245: (11, 1), 247: (6, 2), 253: (6, 1), 255: (9, 2),
}

# Verified 0x72_DungeonTilesetII_v1.7.png rectangles (x, y, w, h).
_RECTS: dict[str, tuple[int, int, int, int]] = {
    "chest_open": (336, 416, 16, 16),
    "flask_red": (288, 336, 16, 16),
    "weapon_arrow": (324, 202, 7, 21),
    "weapon_bow": (289, 195, 14, 26),
    "skull": (288, 432, 16, 16),
    "doors_closed": (32, 240, 32, 32),
}

_SNIPER_PALETTE = {
    (95, 45, 86): (224, 130, 38),
    (159, 41, 78): (250, 203, 62),
    (42, 42, 58): (46, 26, 36),
    (253, 247, 237): (255, 245, 195),
}


def remap_colors(im: Image.Image, mapping: dict[tuple[int, int, int], tuple[int, int, int]]) -> Image.Image:
    """Exact RGB palette swap on non-transparent pixels."""
    arr = np.array(im.convert("RGBA"))
    out = arr.copy()
    alpha = arr[..., 3] > 0
    for src, dst in mapping.items():
        mask = alpha & (arr[..., 0] == src[0]) & (arr[..., 1] == src[1]) & (arr[..., 2] == src[2])
        out[mask, :3] = dst
    return Image.fromarray(out, "RGBA")


def _crop_tight_scale(im: Image.Image, scale: int) -> Image.Image:
    bb = im.getbbox()
    cropped = im.crop(bb) if bb else im
    return cropped.resize((cropped.width * scale, cropped.height * scale), Image.Resampling.NEAREST)


def _scale_tile(atlas: Image.Image, col: int, row: int) -> Image.Image:
    return atlas.crop((col * 16, row * 16, (col + 1) * 16, (row + 1) * 16)).resize(
        (CELL, CELL), Image.Resampling.NEAREST
    )


def _fit_icon(sp: Image.Image, size: int = 20) -> Image.Image:
    """Scale a sprite crisply into a square HUD legend icon."""
    bb = sp.getbbox()
    cropped = sp.crop(bb) if bb else sp
    ratio = min(size / max(1, cropped.width), size / max(1, cropped.height))
    nw, nh = max(1, round(cropped.width * ratio)), max(1, round(cropped.height * ratio))
    resized = cropped.resize((nw, nh), Image.Resampling.NEAREST)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.alpha_composite(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def _build_door(main_sheet: Image.Image) -> Image.Image:
    x, y, w, h = _RECTS["doors_closed"]
    arr = np.array(main_sheet.crop((x, y, x + w, y + h)))
    hh, ww, _ = arr.shape
    visited = np.zeros((hh, ww), dtype=bool)
    stack = [(0, 0), (0, ww - 1), (0, 1), (0, ww - 2)]
    while stack:
        yy, xx = stack.pop()
        if not (0 <= yy < hh and 0 <= xx < ww) or visited[yy, xx]:
            continue
        if tuple(arr[yy, xx, :3]) == (17, 17, 17):
            visited[yy, xx] = True
            arr[yy, xx, 3] = 0
            stack.extend([(yy - 1, xx), (yy + 1, xx), (yy, xx - 1), (yy, xx + 1)])
    door = remap_colors(
        Image.fromarray(arr, "RGBA"),
        {(143, 64, 41): (174, 84, 52), (98, 35, 47): (122, 48, 56), (114, 214, 206): (165, 195, 205)},
    ).resize((CELL, CELL), Image.Resampling.NEAREST)
    pad_grid = (
        "..OOOOO..",
        ".OGGGGGO.",
        ".OG...GO.",
        "OOOOOOOOO",
        "OYYYYYYYO",
        "OYYOOOYAO",
        "OYYOOOYAO",
        "OYYYOYAAO",
        "OYAAAAAAO",
        "OOOOOOOOO",
    )
    pal = {
        "O": (34, 24, 30, 255),
        "G": (225, 205, 155, 255),
        "Y": (250, 203, 62, 255),
        "A": (224, 132, 40, 255),
    }
    pad = Image.new("RGBA", (9, 10), (0, 0, 0, 0))
    for py, row in enumerate(pad_grid):
        for px, ch in enumerate(row):
            if ch in pal:
                pad.putpixel((px, py), pal[ch])
    door.alpha_composite(pad.resize((18, 20), Image.Resampling.NEAREST), (15, 16))
    return door


def _build_key(key_raw: Image.Image) -> tuple[Image.Image, Image.Image]:
    mini = remap_colors(
        key_raw,
        {(111, 62, 67): (42, 26, 34), (244, 180, 27): (250, 203, 62), (203, 129, 94): (218, 128, 46)},
    )
    tile = Image.new("RGBA", (CELL, CELL), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    d.ellipse([8, 30, 40, 40], fill=(12, 8, 16, 145))
    tile.alpha_composite(mini.resize((36, 24), Image.Resampling.NEAREST), (6, 12))
    d.rectangle([36, 8, 38, 10], fill=(255, 245, 190, 255))
    d.rectangle([39, 11, 40, 12], fill=(255, 232, 130, 235))
    return tile, mini


def _build_health(main_sheet: Image.Image) -> Image.Image:
    x, y, w, h = _RECTS["flask_red"]
    flask = main_sheet.crop((x, y, x + w, y + h)).resize((CELL, CELL), Image.Resampling.NEAREST)
    tile = Image.new("RGBA", (CELL, CELL), (0, 0, 0, 0))
    ImageDraw.Draw(tile).ellipse([12, 37, 36, 45], fill=(12, 8, 16, 150))
    tile.alpha_composite(flask, (0, -2))
    return tile


def _build_ammo(main_sheet: Image.Image) -> Image.Image:
    x, y, w, h = _RECTS["weapon_arrow"]
    arr_sp = main_sheet.crop((x, y, x + w, y + h))
    a13 = Image.new("RGBA", (7, 13), (0, 0, 0, 0))
    a13.paste(arr_sp.crop((0, 0, 7, 6)), (0, 0))
    a13.paste(arr_sp.crop((0, 8, 7, 10)), (0, 6))
    a13.paste(arr_sp.crop((0, 16, 7, 21)), (0, 8))
    bundle = Image.new("RGBA", (14, 15), (0, 0, 0, 0))
    bundle.alpha_composite(a13, (0, 2))
    bundle.alpha_composite(a13, (6, 0))
    tile = Image.new("RGBA", (CELL, CELL), (0, 0, 0, 0))
    ImageDraw.Draw(tile).ellipse([11, 35, 37, 43], fill=(12, 8, 16, 145))
    tile.alpha_composite(bundle.resize((28, 30), Image.Resampling.NEAREST), (10, 8))
    return tile


def _build_stair_up(floor_atlas: Image.Image) -> Image.Image:
    raw = floor_atlas.crop((0, 80, 16, 96))
    arr = np.array(raw, dtype=np.float32)
    lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
    t = np.clip((lum - 0.10) / 0.28, 0.0, 1.0)
    yy, _ = np.mgrid[0:16, 0:16]
    t = np.clip(t + 0.22 * (1.0 - yy / 15.0), 0.0, 1.0)
    out = np.zeros_like(arr, dtype=np.uint8)
    out[..., 0] = np.clip(28 + t * 145, 0, 255)
    out[..., 1] = np.clip(48 + t * 175, 0, 255)
    out[..., 2] = np.clip(78 + t * 175, 0, 255)
    out[..., 3] = 255
    sp = Image.fromarray(out, "RGBA").resize((CELL, CELL), Image.Resampling.NEAREST)
    d = ImageDraw.Draw(sp)
    d.rectangle([4, 4, 43, 43], outline=(115, 225, 255, 210), width=2)
    d.rectangle([2, 2, 45, 45], outline=(24, 34, 48, 190), width=2)
    d.polygon(
        [(36, 7), (28, 16), (33, 16), (33, 22), (39, 22), (39, 16), (44, 16)],
        fill=(165, 245, 255, 255),
        outline=(18, 32, 50, 255),
    )
    return sp


def _build_stair_down(floor_atlas: Image.Image) -> Image.Image:
    sp = floor_atlas.crop((32, 32, 48, 48)).resize((CELL, CELL), Image.Resampling.NEAREST)
    d = ImageDraw.Draw(sp)
    d.rectangle([4, 4, 43, 43], outline=(245, 170, 70, 210), width=2)
    d.rectangle([2, 2, 45, 45], outline=(38, 22, 16, 190), width=2)
    d.polygon(
        [(36, 41), (28, 32), (33, 32), (33, 26), (39, 26), (39, 32), (44, 32)],
        fill=(255, 205, 85, 255),
        outline=(42, 22, 12, 255),
    )
    return sp


def _build_start_pad() -> Image.Image:
    tile = Image.new("RGBA", (CELL, CELL), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    d.rectangle([6, 6, 41, 41], fill=(38, 66, 56, 110), outline=(85, 185, 135, 185), width=2)
    tick = (125, 225, 170, 210)
    for cx, cy in ((10, 10), (35, 10), (10, 35), (35, 35)):
        d.rectangle([cx, cy, cx + 2, cy + 2], fill=tick)
    return tile


def _build_sniper_frame(main_sheet: Image.Image, idx: int, bow: Image.Image) -> Image.Image:
    """Compose amber-remapped necromancer (2x) holding weapon_bow (1x) facing right."""
    raw = main_sheet.crop((368 + 16 * idx, 225, 384 + 16 * idx, 248))
    body = _crop_tight_scale(remap_colors(raw, _SNIPER_PALETTE), 2)
    canvas = Image.new("RGBA", (body.width + 10, max(body.height, bow.height)), (0, 0, 0, 0))
    canvas.alpha_composite(body, (0, canvas.height - body.height))
    canvas.alpha_composite(bow, (body.width - 3, canvas.height - bow.height - 2))
    return canvas


def wall_bitmask(grid: np.ndarray, x: int, y: int) -> int:
    """8-neighbor Godot 3x3-minimal wall bitmask (out-of-bounds treated as wall)."""
    h, w = grid.shape
    wall_id = int(Tile.WALL)

    def is_w(nx: int, ny: int) -> bool:
        return int(grid[ny, nx]) == wall_id if (0 <= nx < w and 0 <= ny < h) else True

    n = is_w(x, y - 1)
    e = is_w(x + 1, y)
    s = is_w(x, y + 1)
    ww = is_w(x - 1, y)
    return (
        (1 if n else 0)
        | (2 if (n and e and is_w(x + 1, y - 1)) else 0)
        | (4 if e else 0)
        | (8 if (s and e and is_w(x + 1, y + 1)) else 0)
        | (16 if s else 0)
        | (32 if (s and ww and is_w(x - 1, y + 1)) else 0)
        | (64 if ww else 0)
        | (128 if (n and ww and is_w(x - 1, y - 1)) else 0)
    )


@dataclass(frozen=True)
class SpriteBank:
    floors_clean: tuple[Image.Image, ...]
    floors_shadow: tuple[Image.Image, ...]
    walls: dict[int, Image.Image]
    trap: Image.Image
    goal: Image.Image
    door: Image.Image
    key: Image.Image
    key_mini: Image.Image
    health: Image.Image
    ammo: Image.Image
    stair_up: Image.Image
    stair_down: Image.Image
    start_pad: Image.Image
    agent_idle: tuple[Image.Image, ...]
    agent_run: tuple[Image.Image, ...]
    agent_hit: Image.Image
    agent_dead: Image.Image
    patrol_idle: tuple[Image.Image, ...]
    patrol_run: tuple[Image.Image, ...]
    chaser_idle: tuple[Image.Image, ...]
    chaser_run: tuple[Image.Image, ...]
    sniper: tuple[Image.Image, ...]
    legend_icons: dict[str, Image.Image]


@cache
def load_sprites() -> SpriteBank:
    main = Image.open(ASSETS_DIR / "0x72_DungeonTilesetII_v1.7.png").convert("RGBA")
    floor_atlas = Image.open(ASSETS_DIR / "atlas_floor-16x16.png").convert("RGBA")
    wall_atlas = Image.open(ASSETS_DIR / "atlas_walls_low-16x16.png").convert("RGBA")
    key_raw = Image.open(ASSETS_DIR / "key_18x12.png").convert("RGBA")

    floors_clean = tuple(
        _scale_tile(floor_atlas, c, r) for c, r in ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))
    )
    floors_shadow = tuple(_scale_tile(floor_atlas, c, 1) for c in (3, 4, 5, 6))
    walls = {mask: _scale_tile(wall_atlas, col, row) for mask, (col, row) in WALL_AUTOTILE_MAP.items()}

    trap = remap_colors(
        floor_atlas.crop((48, 48, 64, 64)),
        {
            (72, 59, 58): (56, 26, 34),
            (119, 92, 85): (122, 42, 54),
            (34, 34, 34): (26, 14, 20),
            (60, 159, 156): (225, 58, 56),
            (253, 247, 237): (255, 242, 232),
        },
    ).resize((CELL, CELL), Image.Resampling.NEAREST)

    gx, gy, gw, gh = _RECTS["chest_open"]
    goal = main.crop((gx, gy, gx + gw, gy + gh)).resize((CELL, CELL), Image.Resampling.NEAREST)
    door = _build_door(main)
    key, key_mini = _build_key(key_raw)
    health = _build_health(main)
    ammo = _build_ammo(main)
    stair_up = _build_stair_up(floor_atlas)
    stair_down = _build_stair_down(floor_atlas)
    start_pad = _build_start_pad()

    agent_idle = tuple(_crop_tight_scale(main.crop((128 + 16 * i, 100, 144 + 16 * i, 128)), 2) for i in range(4))
    agent_run = tuple(_crop_tight_scale(main.crop((192 + 16 * i, 100, 208 + 16 * i, 128)), 2) for i in range(4))
    agent_hit = _crop_tight_scale(main.crop((256, 100, 272, 128)), 2)
    sx, sy, sw, sh = _RECTS["skull"]
    agent_dead = _crop_tight_scale(main.crop((sx, sy, sx + sw, sy + sh)), 3)

    patrol_idle = tuple(_crop_tight_scale(main.crop((368 + 16 * i, 88, 384 + 16 * i, 104)), 3) for i in range(4))
    patrol_run = tuple(_crop_tight_scale(main.crop((432 + 16 * i, 88, 448 + 16 * i, 104)), 3) for i in range(4))
    chaser_idle = tuple(_crop_tight_scale(main.crop((368 + 16 * i, 273, 384 + 16 * i, 296)), 2) for i in range(4))
    chaser_run = tuple(_crop_tight_scale(main.crop((432 + 16 * i, 273, 448 + 16 * i, 296)), 2) for i in range(4))

    bx, by, bw, bh = _RECTS["weapon_bow"]
    bow = main.crop((bx, by, bx + bw, by + bh))
    sniper = tuple(_build_sniper_frame(main, i, bow) for i in range(4))

    legend_icons = {
        "Agent": _fit_icon(agent_idle[0]),
        "Goal": _fit_icon(goal),
        "Key": _fit_icon(key_mini),
        "Door": _fit_icon(door),
        "Up": _fit_icon(stair_up),
        "Down": _fit_icon(stair_down),
        "Trap": _fit_icon(trap),
        "HP": _fit_icon(health),
        "Ammo": _fit_icon(ammo),
        "Patrol": _fit_icon(patrol_idle[0]),
        "Chaser": _fit_icon(chaser_idle[0]),
        "Sniper": _fit_icon(sniper[0]),
    }

    return SpriteBank(
        floors_clean=floors_clean,
        floors_shadow=floors_shadow,
        walls=walls,
        trap=trap,
        goal=goal,
        door=door,
        key=key,
        key_mini=key_mini,
        health=health,
        ammo=ammo,
        stair_up=stair_up,
        stair_down=stair_down,
        start_pad=start_pad,
        agent_idle=agent_idle,
        agent_run=agent_run,
        agent_hit=agent_hit,
        agent_dead=agent_dead,
        patrol_idle=patrol_idle,
        patrol_run=patrol_run,
        chaser_idle=chaser_idle,
        chaser_run=chaser_run,
        sniper=sniper,
        legend_icons=legend_icons,
    )

"""Draw one maze frame and its status panel."""

from contextlib import suppress
from functools import cache

from PIL import Image, ImageDraw, ImageFont

from mfm.entities.enemies import SniperEnemy
from mfm.env.tiles import Tile

CELL = 48
HUD_W = 220
FONT_SIZE_TILE = int(CELL * 0.65)
FONT_SIZE_UNIT = int(CELL * 0.48)
FONT_SIZE_HUD = 16
FONT_SIZE_HUD_TITLE = 20
TILE_COLOR = {
    Tile.FLOOR: (250, 250, 250),
    Tile.WALL: (40, 40, 40),
    Tile.STAIR_UP: (180, 180, 255),
    Tile.STAIR_DOWN: (150, 150, 220),
    Tile.GOAL: (255, 255, 100),
    Tile.TRAP: (255, 80, 80),
    Tile.START: (180, 255, 180),
    Tile.DOOR: (180, 140, 100),
    Tile.KEY: (220, 180, 80),
    Tile.HEALTH_PACK: (255, 200, 200),
    Tile.AMMO_PACK: (240, 240, 150),
}

TILE_LABEL = {
    Tile.STAIR_UP: "SU",
    Tile.STAIR_DOWN: "SD",
    Tile.GOAL: "G",
    Tile.TRAP: "X",
    Tile.START: "S",
    Tile.DOOR: "D",
    Tile.KEY: "K",
    Tile.HEALTH_PACK: "+",
    Tile.AMMO_PACK: "A",
}

ENEMY_STYLE = {
    "patrol": ((200, 100, 200), "P"),
    "chaser": ((255, 50, 50), "E"),
    "sniper": ((255, 165, 0), "S"),
}


@cache
def _get_font(size):
    paths = [
        "Arial.ttf",
        "arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "LiberationSans-Bold.ttf",
    ]
    for p in paths:
        with suppress(OSError):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_frame(env, step_num=0, total_reward=0.0, model_name="PPO"):
    """Draw the current floor and the status panel on the right."""
    FONT_TILE = _get_font(FONT_SIZE_TILE)
    FONT_UNIT = _get_font(FONT_SIZE_UNIT)
    FONT_HUD = _get_font(FONT_SIZE_HUD)
    FONT_HUD_TITLE = _get_font(FONT_SIZE_HUD_TITLE)
    title_width = FONT_HUD_TITLE.getlength(model_name)
    if title_width > HUD_W - 16:
        FONT_HUD_TITLE = _get_font(max(1, int(FONT_SIZE_HUD_TITLE * (HUD_W - 16) / title_width)))
    FONT_HUD_BIG = _get_font(28)
    g = env.floors[env.agent.floor]
    h, w = g.shape
    map_w, map_h = w * CELL, h * CELL
    img_w = map_w + HUD_W
    img_h = max(map_h, 400)

    img = Image.new("RGB", (img_w, img_h), (245, 245, 245))
    d = ImageDraw.Draw(img)

    # ── Draw tiles ───────────────────────────────────────────
    for y in range(h):
        for x in range(w):
            t = int(g[y][x])
            x1, y1 = x * CELL, y * CELL
            c = TILE_COLOR.get(t, (250, 250, 250))
            d.rectangle(
                [x1, y1, x1 + CELL - 2, y1 + CELL - 2], fill=c, outline=(150, 150, 150)
            )
            lb = TILE_LABEL.get(t)
            if lb:
                d.text(
                    (x1 + CELL // 2, y1 + CELL // 2),
                    lb,
                    fill=(0, 0, 0),
                    font=FONT_TILE,
                    anchor="mm",
                )

    # ── Sniper laser paths ───────────────────────────────────
    for e in env.enemies:
        if isinstance(e, SniperEnemy) and e.charging and e.floor == env.agent.floor:
            for lx, ly in e.laser_path:
                d.rectangle(
                    [
                        lx * CELL + CELL // 3,
                        ly * CELL + CELL // 3,
                        lx * CELL + 2 * CELL // 3,
                        ly * CELL + 2 * CELL // 3,
                    ],
                    fill=(255, 50, 50, 180),
                )

    # ── Enemies ──────────────────────────────────────────────
    for e in env.enemies:
        if e.alive and e.floor == env.agent.floor:
            ec, lbl = ENEMY_STYLE.get(e.etype, ((150, 150, 150), "?"))
            d.ellipse(
                [
                    e.x * CELL + 4,
                    e.y * CELL + 4,
                    e.x * CELL + CELL - 6,
                    e.y * CELL + CELL - 6,
                ],
                fill=ec,
                outline=(0, 0, 0),
                width=2,
            )
            d.text(
                (e.x * CELL + CELL // 2, e.y * CELL + CELL // 2),
                lbl,
                fill=(255, 255, 255),
                font=FONT_UNIT,
                anchor="mm",
            )

    # ── Projectiles ──────────────────────────────────────────
    for bx, by, owner in env.ballistics.positions(env.agent.floor):
        bc = (200, 200, 0) if owner == "agent" else (255, 0, 0)
        d.ellipse(
            [
                bx * CELL + CELL // 3,
                by * CELL + CELL // 3,
                bx * CELL + 2 * CELL // 3,
                by * CELL + 2 * CELL // 3,
            ],
            fill=bc,
        )

    # ── Agent ────────────────────────────────────────────────
    a = env.agent
    if a.hp <= 1:
        ac = (255, 100, 100)
    elif a.keys > 0:
        ac = (100, 200, 100)
    else:
        ac = (100, 150, 255)
    ax1, ay1 = a.x * CELL + 5, a.y * CELL + 5
    d.ellipse(
        [ax1, ay1, ax1 + CELL - 10, ay1 + CELL - 10],
        fill=ac,
        outline=(0, 0, 0),
        width=2,
    )
    d.text(
        (a.x * CELL + CELL // 2, a.y * CELL + CELL // 2),
        "@",
        fill=(0, 0, 0),
        font=FONT_UNIT,
        anchor="mm",
    )

    # ── HUD Panel ────────────────────────────────────────────
    hx = map_w + 8
    d.rectangle([map_w, 0, img_w, img_h], fill=(30, 30, 45))

    d.text(
        (hx + HUD_W // 2 - 8, 12),
        model_name,
        fill=(255, 255, 255),
        font=FONT_HUD_TITLE,
        anchor="mt",
    )

    level_cfg = env.cfg
    level_name = level_cfg.get("name", "?")
    d.text(
        (hx + HUD_W // 2 - 8, 38),
        f"Level: {level_name}",
        fill=(180, 180, 200),
        font=FONT_HUD,
        anchor="mt",
    )

    hy = 70
    stats = [
        ("Floor", f"{a.floor + 1}/{env.nf}", (180, 180, 255)),
        ("Steps", f"{a.steps}/{env.max_steps}", (200, 200, 200)),
        (
            "Score",
            f"{total_reward:+.1f}",
            (100, 255, 100) if total_reward >= 0 else (255, 100, 100),
        ),
        ("HP", f"{a.hp}/{a.max_hp}", _hp_color(a.hp, a.max_hp)),
        ("Ammo", f"{a.ammo}/{a.max_ammo}", (240, 240, 150)),
        ("Stamina", f"{a.stamina}/{a.max_stamina}", (200, 200, 200)),
        ("Keys", str(a.keys), (220, 180, 80)),
        ("Noise", str(a.noise_level), (255, 200, 150)),
    ]

    for label, val, color in stats:
        d.text((hx + 6, hy), label, fill=(140, 140, 160), font=FONT_HUD)
        d.text((hx + HUD_W - 16, hy), val, fill=color, font=FONT_HUD_BIG, anchor="rt")
        hy += 36

    # ── Legend ────────────────────────────────────────────────
    hy += 10
    d.text((hx + 6, hy), "── Legend ──", fill=(120, 120, 140), font=FONT_HUD)
    hy += 24
    legend = [
        ((100, 150, 255), "@  Agent"),
        ((255, 255, 100), "G  Goal"),
        ((255, 80, 80), "X  Trap"),
        ((180, 140, 100), "D  Door"),
        ((220, 180, 80), "K  Key"),
        ((180, 180, 255), "SU Stair Up"),
        ((200, 100, 200), "P  Patrol"),
        ((255, 50, 50), "E  Chaser"),
        ((255, 165, 0), "S  Sniper"),
    ]
    for color, text in legend:
        d.rectangle(
            [hx + 6, hy + 1, hx + 18, hy + 13], fill=color, outline=(80, 80, 80)
        )
        d.text((hx + 24, hy), text, fill=(180, 180, 190), font=FONT_HUD)
        hy += 18

    return img


def _hp_color(hp, max_hp):
    ratio = hp / max(max_hp, 1)
    if ratio > 0.6:
        return (100, 255, 100)
    if ratio > 0.3:
        return (255, 200, 80)
    return (255, 80, 80)

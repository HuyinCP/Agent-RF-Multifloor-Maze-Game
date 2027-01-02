"""Draw one 2D pixel-art maze frame and its obsidian status HUD."""

from __future__ import annotations

from contextlib import suppress
from functools import cache

from PIL import Image, ImageDraw, ImageFont

from mfm.entities.enemies import SniperEnemy
from mfm.env.tiles import Tile
from mfm.rendering.sprites import CELL, load_sprites, wall_bitmask

HUD_W = 240
HUD_MIN_H = 560
BG_VOID = (34, 34, 34)  # Exact RGB of solid subterranean wall interior (#222222)

# Preserved palette exports for backwards compatibility.
TILE_COLOR = {
    Tile.FLOOR: (72, 59, 58),
    Tile.WALL: (34, 34, 34),
    Tile.STAIR_UP: (115, 225, 255),
    Tile.STAIR_DOWN: (245, 170, 70),
    Tile.GOAL: (250, 203, 62),
    Tile.TRAP: (225, 58, 56),
    Tile.START: (85, 185, 135),
    Tile.DOOR: (174, 84, 52),
    Tile.KEY: (250, 203, 62),
    Tile.HEALTH_PACK: (235, 85, 85),
    Tile.AMMO_PACK: (230, 210, 140),
}

ENEMY_STYLE = {
    "patrol": ((170, 95, 235), "P"),
    "chaser": ((235, 65, 65), "E"),
    "sniper": ((245, 175, 45), "S"),
}

_STATUS_BADGES = {
    "continue": ((38, 32, 48, 255), (86, 74, 96, 255), (175, 170, 195, 255), "ACTIVE"),
    "win": ((38, 145, 82, 255), (145, 255, 175, 255), (255, 255, 255, 255), "VICTORY!"),
    "death": ((170, 38, 46, 255), (255, 155, 155, 255), (255, 255, 255, 255), "DEFEATED"),
    "timeout": ((158, 108, 32, 255), (255, 225, 130, 255), (255, 255, 255, 255), "TIME UP"),
}

_LEGEND_ORDER = (
    ("Agent", "Goal"),
    ("Key", "Door"),
    ("Up", "Down"),
    ("Trap", "HP"),
    ("Ammo", "Patrol"),
    ("Chaser", "Sniper"),
)


@cache
def _get_font(size: int):
    paths = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "Arial.ttf",
        "arial.ttf",
    )
    for path in paths:
        with suppress(OSError):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _infer_outcome(env, outcome: str | None) -> str:
    if outcome is not None:
        return outcome
    env_outcome = getattr(env, "outcome", None)
    if env_outcome in _STATUS_BADGES:
        return env_outcome
    agent = env.agent
    if not agent.alive:
        return "death"
    grid = env.floors[agent.floor]
    if int(grid[agent.y, agent.x]) == int(Tile.GOAL):
        return "win"
    if agent.steps >= env.max_steps:
        return "timeout"
    return "continue"


def _hp_bar_color(hp: int, max_hp: int) -> tuple[int, int, int, int]:
    ratio = hp / max(max_hp, 1)
    if ratio > 0.5:
        return (85, 215, 120, 255)
    if ratio > 0.25:
        return (245, 185, 65, 255)
    return (235, 72, 72, 255)


def _draw_alert_pill(d: ImageDraw.ImageDraw, px: int, py: int, symbol: str, fill, border, font) -> None:
    box = [px + 33, py + 1, px + 46, py + 15]
    d.rounded_rectangle(box, radius=3, fill=fill, outline=border, width=1)
    d.text((px + 40, py + 8), symbol, fill=(255, 255, 255, 255), font=font, anchor="mm")


def _draw_lasers(d: ImageDraw.ImageDraw, env) -> None:
    agent = env.agent
    for e in env.enemies:
        if not (isinstance(e, SniperEnemy) and e.alive and e.charging and e.floor == agent.floor and e.laser_path):
            continue
        thick = 4 + e.charge * 2
        cx0, cy0 = e.x * CELL + CELL // 2, e.y * CELL + CELL // 2
        lx_end, ly_end = e.laser_path[-1]
        cx1, cy1 = lx_end * CELL + CELL // 2, ly_end * CELL + CELL // 2
        d.line([(cx0, cy0), (cx1, cy1)], fill=(255, 65, 45, 110), width=thick + 8)
        d.line([(cx0, cy0), (cx1, cy1)], fill=(255, 195, 85, 225), width=max(3, thick))
        d.line([(cx0, cy0), (cx1, cy1)], fill=(255, 248, 220, 240), width=max(2, thick - 4))
        for lx, ly in e.laser_path:
            x0, y0, x1, y1 = lx * CELL + 5, ly * CELL + 5, (lx + 1) * CELL - 6, (ly + 1) * CELL - 6
            for seg in (
                [(x0, y0 + 8), (x0, y0), (x0 + 8, y0)],
                [(x1 - 8, y0), (x1, y0), (x1, y0 + 8)],
                [(x0, y1 - 8), (x0, y1), (x0 + 8, y1)],
                [(x1 - 8, y1), (x1, y1), (x1, y1 - 8)],
            ):
                d.line(seg, fill=(255, 95, 70, 225), width=2)
            if lx == agent.x and ly == agent.y and agent.alive:
                d.ellipse([x0 + 3, y0 + 3, x1 - 3, y1 - 3], outline=(255, 225, 95, 230), width=2)


def _draw_projectiles(d: ImageDraw.ImageDraw, env) -> None:
    floor = env.agent.floor
    for b in env.ballistics.bullets:
        if not (b.alive and b.floor == floor):
            continue
        cx, cy = b.x * CELL + CELL // 2, b.y * CELL + CELL // 2
        tail = (cx - b.dx * 13, cy - b.dy * 13)
        head = (cx + b.dx * 9, cy + b.dy * 9)
        if b.owner == "agent":
            d.line([tail, head], fill=(255, 210, 65, 160), width=10)
            d.line([tail, head], fill=(255, 242, 130, 255), width=6)
            d.ellipse([head[0] - 4, head[1] - 4, head[0] + 4, head[1] + 4], fill=(255, 255, 240, 255))
        else:
            d.line([tail, head], fill=(255, 55, 40, 170), width=10)
            d.line([tail, head], fill=(255, 130, 55, 255), width=6)
            d.ellipse([head[0] - 4, head[1] - 4, head[0] + 4, head[1] + 4], fill=(255, 235, 190, 255))


def render_frame(env, step_num: int = 0, total_reward: float = 0.0, model_name: str = "PPO", outcome: str | None = None):
    """Draw the current floor (anchored at top-left (0, 0)) and side status HUD."""
    sp = load_sprites()
    state_outcome = _infer_outcome(env, outcome)
    grid = env.floors[env.agent.floor]
    h, w = grid.shape
    map_w, map_h = w * CELL, h * CELL
    img_w = map_w + HUD_W
    img_h = max(map_h, HUD_MIN_H)

    img = Image.new("RGBA", (img_w, img_h), BG_VOID + (255,))
    d = ImageDraw.Draw(img)

    # ── 1. Terrain & Static Props ────────────────────────────
    wall_id = int(Tile.WALL)
    floor_idx = env.agent.floor
    for y in range(h):
        for x in range(w):
            t = int(grid[y, x])
            px, py = x * CELL, y * CELL
            if t == wall_id:
                tile_im = sp.walls.get(wall_bitmask(grid, x, y), sp.walls[0])
                img.alpha_composite(tile_im, (px, py))
                continue

            north_wall = y > 0 and int(grid[y - 1, x]) == wall_id
            hv = x * 37 + y * 91 + floor_idx * 17
            if north_wall:
                base_tile = sp.floors_shadow[hv % len(sp.floors_shadow)]
            elif hv % 5:
                base_tile = sp.floors_clean[0]
            else:
                base_tile = sp.floors_clean[1 + hv % (len(sp.floors_clean) - 1)]
            img.alpha_composite(base_tile, (px, py))

            if t == Tile.TRAP:
                img.alpha_composite(sp.trap, (px, py))
            elif t == Tile.STAIR_UP:
                img.alpha_composite(sp.stair_up, (px, py))
            elif t == Tile.STAIR_DOWN:
                img.alpha_composite(sp.stair_down, (px, py))
            elif t == Tile.START:
                img.alpha_composite(sp.start_pad, (px, py))
            elif t == Tile.GOAL:
                d.ellipse([px + 5, py + 12, px + 43, py + 44], fill=(250, 203, 62, 65))
                img.alpha_composite(sp.goal, (px, py))
            elif t == Tile.DOOR:
                img.alpha_composite(sp.door, (px, py))
            elif t == Tile.KEY:
                img.alpha_composite(sp.key, (px, py))
            elif t == Tile.HEALTH_PACK:
                img.alpha_composite(sp.health, (px, py))
            elif t == Tile.AMMO_PACK:
                img.alpha_composite(sp.ammo, (px, py))

    # ── 2. Sniper Laser Telegraph (under characters) ─────────
    _draw_lasers(d, env)

    # ── 3. Entities (ground shadows, role rings, sprites) ────
    def blit_unit(sprite: Image.Image, gx: int, gy: int, *, flip: bool = False, ring=None, ring_w: int = 2) -> None:
        unit = sprite.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else sprite
        px, py = gx * CELL, gy * CELL
        d.ellipse([px + 8, py + 34, px + 40, py + 45], fill=(10, 8, 14, 160))
        if ring:
            d.ellipse([px + 4, py + 31, px + 44, py + 46], outline=ring, width=ring_w)
        img.alpha_composite(unit, (px + (CELL - unit.width) // 2, max(0, py + CELL - unit.height - 5)))

    anim = step_num % 4
    f_mini = _get_font(11)

    for e in env.enemies:
        if not (e.alive and e.floor == floor_idx):
            continue
        px, py = e.x * CELL, e.y * CELL
        moved = (e.x, e.y) != (getattr(e, "old_x", e.x), getattr(e, "old_y", e.y))
        if e.etype == "patrol":
            alert = getattr(e, "state", "patrol") == "investigate"
            frame = sp.patrol_run[anim] if moved else sp.patrol_idle[anim]
            blit_unit(
                frame,
                e.x,
                e.y,
                flip=(e.x < getattr(e, "old_x", e.x)),
                ring=(220, 130, 255, 255) if alert else (170, 95, 235, 195),
                ring_w=3 if alert else 2,
            )
            if alert:
                _draw_alert_pill(d, px, py, "?", (145, 70, 210, 240), (235, 190, 255, 255), f_mini)
        elif e.etype == "chaser":
            chasing = getattr(e, "state", "idle") == "chase"
            frame = sp.chaser_run[anim] if (chasing or moved) else sp.chaser_idle[anim]
            blit_unit(
                frame,
                e.x,
                e.y,
                flip=(e.x < getattr(e, "old_x", e.x)),
                ring=(255, 65, 65, 255) if chasing else (215, 65, 65, 190),
                ring_w=3 if chasing else 2,
            )
            if chasing:
                _draw_alert_pill(d, px, py, "!", (205, 42, 48, 245), (255, 185, 185, 255), f_mini)
            if getattr(e, "hp", 2) < 2:
                # 2-pip mini HP bar cleanly above damaged Chaser.
                for idx in range(2):
                    bx = px + 13 + idx * 12
                    fill = (240, 75, 75, 255) if idx < e.hp else (42, 32, 46, 230)
                    d.rectangle([bx, py + 1, bx + 9, py + 5], fill=fill, outline=(20, 14, 24, 255))
        else:
            charging = bool(getattr(e, "charging", False))
            sniper_dir = getattr(e, "dir", (1, 0))
            blit_unit(
                sp.sniper[anim],
                e.x,
                e.y,
                flip=(sniper_dir[0] < 0),
                ring=(255, 210, 65, 255) if charging else (240, 155, 40, 200),
                ring_w=3 if charging else 2,
            )
            if charging:
                charge = int(getattr(e, "charge", 1))
                for idx in range(3):
                    bx = px + 9 + idx * 11
                    fill = (255, 210, 65, 255) if idx < charge else (46, 34, 42, 230)
                    d.rectangle([bx, py + 2, bx + 8, py + 6], fill=fill, outline=(28, 18, 20, 255))

    # ── 4. Agent ─────────────────────────────────────────────
    a = env.agent
    if not a.alive:
        blit_unit(sp.agent_dead, a.x, a.y, ring=(255, 60, 60, 255), ring_w=3)
    else:
        low_hp = a.hp <= max(1, int(a.max_hp * 0.25))
        moved = (a.x, a.y) != (getattr(a, "old_x", a.x), getattr(a, "old_y", a.y))
        if low_hp:
            agent_sp = sp.agent_hit
            agent_ring = (255, 65, 65, 255)
        else:
            agent_sp = sp.agent_run[anim] if moved else sp.agent_idle[anim]
            agent_ring = (250, 205, 65, 250) if a.keys > 0 else (90, 210, 255, 235)
        blit_unit(agent_sp, a.x, a.y, flip=(a.last_dir[0] < 0), ring=agent_ring, ring_w=3)
        if a.keys > 0:
            img.alpha_composite(sp.key_mini, (a.x * CELL + 28, a.y * CELL + 2))

    # ── 5. Directional Projectiles (above characters) ────────
    _draw_projectiles(d, env)

    # ── 6. Obsidian Side HUD ─────────────────────────────────
    d.rectangle([map_w, 0, img_w, img_h], fill=(22, 18, 28, 255))
    d.rectangle([map_w, 0, map_w + 3, img_h], fill=(92, 76, 86, 255))
    d.rectangle([map_w + 3, 0, map_w + 4, img_h], fill=(48, 40, 56, 255))

    hx = map_w + 16
    hw = HUD_W - 30
    f_title = _get_font(21)
    title_w = f_title.getlength(model_name)
    if title_w > hw - 4:
        f_title = _get_font(max(11, int(21 * (hw - 4) / title_w)))
    f_sub = _get_font(13)
    f_lbl = _get_font(13)
    f_val = _get_font(19)
    f_badge = _get_font(17)
    f_leg = _get_font(13)

    d.rounded_rectangle([hx - 4, 10, hx + hw + 4, 66], radius=6, fill=(34, 28, 42, 255), outline=(82, 68, 82, 255), width=2)
    d.text((hx + hw // 2, 28), model_name, fill=(255, 242, 215, 255), font=f_title, anchor="mm")
    level_name = env.cfg.get("name", "?")
    level_num = getattr(env, "level", None)
    subtitle = f"L{level_num} · {level_name}" if level_num is not None else f"Level: {level_name}"
    d.text((hx + hw // 2, 52), subtitle, fill=(185, 175, 200, 255), font=f_sub, anchor="mm")

    y = 76
    stat_rows = (
        ("FLOOR", f"{a.floor + 1}/{env.nf}", (135, 210, 255, 255)),
        ("STEPS", f"{step_num}/{env.max_steps}", (235, 230, 240, 255)),
        ("SCORE", f"{total_reward:+.1f}", (105, 235, 145, 255) if total_reward >= 0 else (255, 105, 105, 255)),
    )
    for label, val, col in stat_rows:
        d.text((hx, y + 3), label, fill=(155, 148, 172, 255), font=f_lbl)
        d.text((hx + hw, y), val, fill=col, font=f_val, anchor="rt")
        y += 27

    y = 162
    bars = (
        ("HP", a.hp, a.max_hp, _hp_bar_color(a.hp, a.max_hp)),
        ("AMMO", a.ammo, a.max_ammo, (245, 200, 70, 255)),
        ("STAMINA", a.stamina, a.max_stamina, (90, 195, 245, 255)),
    )
    for label, cur, mx, col in bars:
        muted = mx <= 0
        d.text((hx, y), label, fill=(125, 118, 140, 255) if muted else (175, 168, 192, 255), font=f_lbl)
        d.text((hx + hw, y), f"{cur}/{mx}", fill=(140, 134, 154, 255) if muted else (245, 240, 248, 255), font=f_lbl, anchor="rt")
        d.rounded_rectangle([hx, y + 18, hx + hw, y + 31], radius=3, fill=(44, 36, 52, 255), outline=(78, 66, 82, 255))
        if mx > 0 and cur > 0:
            fill_w = max(5, int((hw - 2) * min(1.0, cur / mx)))
            d.rounded_rectangle([hx + 1, y + 19, hx + 1 + fill_w, y + 30], radius=2, fill=col)
        y += 38

    img.alpha_composite(sp.key_mini, (hx, 282))
    d.text((hx + 23, 281), f"KEYS: {a.keys}", fill=(250, 210, 85, 255), font=f_lbl)
    noise_col = (255, 185, 85, 255) if a.noise_level > 3 else (175, 168, 192, 255)
    d.text((hx + hw, 281), f"NOISE: {a.noise_level}", fill=noise_col, font=f_lbl, anchor="rt")

    bg_b, edge_b, fg_b, text_b = _STATUS_BADGES.get(state_outcome, _STATUS_BADGES["continue"])
    d.rounded_rectangle([hx - 2, 310, hx + hw + 2, 342], radius=5, fill=bg_b, outline=edge_b, width=2)
    d.text((hx + hw // 2, 326), text_b, fill=fg_b, font=f_badge, anchor="mm")

    # ── 7. 2-Column Pixel-Art Sprite Legend ──────────────────
    d.text((hx, 356), "LEGEND", fill=(145, 138, 165, 255), font=f_lbl)
    ly = 378
    col_x = (hx, hx + hw // 2 + 4)
    for left_name, right_name in _LEGEND_ORDER:
        for cx, name in zip(col_x, (left_name, right_name)):
            img.alpha_composite(sp.legend_icons[name], (cx, ly))
            d.text((cx + 25, ly + 10), name, fill=(215, 210, 225, 255), font=f_leg, anchor="lm")
        ly += 28

    return img.convert("RGB")

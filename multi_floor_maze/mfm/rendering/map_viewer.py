"""Compact vector maps and gameplay snapshots for the scenario inspector."""

from base64 import b64encode
from dataclasses import dataclass
from itertools import pairwise

from mfm.env import MazeEnv
from mfm.env.tiles import DIR_DELTA, Tile


@dataclass
class Frame:
    """Only the visible state is copied; the environment never enters the UI cache."""

    floors: list
    position: tuple[int, int, int]
    enemies: list
    bullets: list
    lasers: list
    hp: int
    ammo: int
    keys: int
    stamina: int
    outcome: str


def _snapshot(env, info):
    agent = env.agent
    return Frame(
        floors=[floor.copy() for floor in env.floors],
        position=(agent.x, agent.y, agent.floor),
        enemies=[(e.x, e.y, e.floor, e.etype) for e in env.enemies if e.alive],
        bullets=[(b.x, b.y, b.floor) for b in env.ballistics.bullets if b.alive],
        lasers=[
            (x, y, e.floor)
            for e in env.enemies
            if e.alive
            for x, y in getattr(e, "laser_path", ())
        ],
        hp=agent.hp,
        ammo=agent.ammo,
        keys=agent.keys,
        stamina=agent.stamina,
        outcome=info["outcome"],
    )


def replay(scenario):
    """Run the stored solution through the game, stopping on the first terminal step."""
    env = MazeEnv(config=scenario.config)
    try:
        _, info = env.reset(options={"scenario": scenario})
        frames = [_snapshot(env, info)]
        for action in scenario.solution:
            _, _, terminated, truncated, info = env.step(action)
            frames.append(_snapshot(env, info))
            if terminated or truncated:
                break
        return frames
    finally:
        env.close()


def static_path(map_data, actions):
    """Convert the solver's walk and stair actions to xyz coordinates."""
    x, y, f = map_data["start"]
    path = [(x, y, f)]
    for action in actions:
        if action == 9:
            stair = map_data["floors"][f][y][x]
            f += {Tile.STAIR_UP: 1, Tile.STAIR_DOWN: -1}[stair]
        else:
            dx, dy = DIR_DELTA[action]
            x += dx
            y += dy
        path.append((x, y, f))
    return path


# Each symbol uses a 32-unit cell. The legend and the map share the same artwork.
_SYMBOLS = {
    Tile.START: ("Xuất phát", "#97bee9", "M11 10H21V22H11Z"),
    Tile.GOAL: ("Đích", "#74ebac", "M10 24V8H23L20 13L23 18H10"),
    Tile.STAIR_UP: ("Lên tầng", "#cab7fa", "M16 23V9M10 15L16 9L22 15"),
    Tile.STAIR_DOWN: ("Xuống tầng", "#cab7fa", "M16 9V23M10 17L16 23L22 17"),
    Tile.DOOR: (
        "Cửa",
        "#ffca65",
        "M10 14H22V23H10ZM12 14V12a4 4 0 0 1 8 0V14M16 18V19",
    ),
    Tile.KEY: (
        "Chìa",
        "#ffca65",
        "M17 12a4 4 0 1 1 8 0a4 4 0 1 1 -8 0M18 15L9 24M10 23L8 21M13 20L11 18",
    ),
    Tile.TRAP: ("Bẫy", "#ff947f", "M16 8L25 23H7ZM16 14V17M16 20V20.1"),
    Tile.HEALTH_PACK: ("Máu", "#f4f9ff", "M16 10V22M10 16H22"),
    Tile.AMMO_PACK: (
        "Đạn",
        "#95dafa",
        "M11 19V12L13 9L15 12V19ZM19 19V12L21 9L23 12V19ZM11 23H23",
    ),
}
_ENEMIES = {
    "patrol": ("Tuần tra", "P"),
    "chaser": ("Truy đuổi", "C"),
    "sniper": ("Bắn tỉa", "S"),
}
_AGENT = '<circle cx="16" cy="16" r="11" fill="#0c6465" stroke="white" stroke-width="2"/><circle cx="16" cy="16" r="5" fill="#51f3d7"/>'
_ROUTE = "#53efd1"
_PATROL = "#fc88b0"


def _icon(kind):
    if kind in _ENEMIES:
        letter = _ENEMIES[kind][1]
        return (
            f'<circle cx="16" cy="16" r="12" fill="{_PATROL}" stroke="#5f193c" stroke-width="2"/>'
            f'<text x="16" y="22" font-family="sans-serif" font-weight="bold" font-size="17" fill="#480d28" text-anchor="middle">{letter}</text>'
        )
    _, color, path = _SYMBOLS[kind]
    return (
        f'<rect x="3" y="3" width="26" height="26" rx="7" fill="{color}"/>'
        f'<path d="{path}" fill="none" stroke="#102339" stroke-width="2.7" stroke-linejoin="round" stroke-linecap="round"/>'
    )


def _at(x, y, art):
    return f'<g transform="translate({32 * x} {32 * y})">{art}</g>'


def _point(x, y):
    return f"{x * 32 + 16},{y * 32 + 16}"


def _patrol_overlay(waypoints):
    """Link ordered patrol targets, which may differ from actual movement."""
    if not waypoints:
        return ""
    points = " ".join(_point(x, y) for x, y in waypoints)
    line = f'<polygon points="{points}" stroke="{_PATROL}" stroke-width="2.5" stroke-dasharray="4 4" fill="none"/>'
    dots = "".join(
        _at(x, y, f'<circle cx="16" cy="16" r="4" fill="{_PATROL}"/>')
        for x, y in waypoints
    )
    return line + dots


def floor_svg(frame, floor, path=(), patrols=()):
    """Draw one floor, including only the walk segments on that same floor."""
    grid = frame.floors[floor]
    height, width = grid.shape
    # Dark walls and slate walkable tiles leave the bright symbols legible.
    layers = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width * 32} {height * 32}">',
        '<rect width="100%" height="100%" rx="12" fill="#0f1b2c"/>',
    ]
    icons = []
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            if cell == Tile.WALL:
                continue
            layers.append(
                f'<rect x="{x * 32}" y="{y * 32}" width="31" height="31" rx="2" fill="#36495e"/>'
            )
            if cell in _SYMBOLS:
                icons.append(_at(x, y, _icon(cell)))

    segments = "".join(
        f"M{_point(x, y)}L{_point(tx, ty)}"
        for (x, y, f), (tx, ty, tf) in pairwise(path)
        if f == tf == floor
    )
    if segments:
        layers.append(
            f'<path d="{segments}" fill="none" stroke="{_ROUTE}" stroke-width="5" stroke-linecap="round"/>'
        )
    for patrol in patrols:
        if patrol["floor"] == floor and patrol["type"] == "patrol":
            layers.append(_patrol_overlay(patrol.get("waypoints")))
    layers.extend(icons)
    for x, y, f in frame.lasers:
        if f == floor:
            layers.append(
                _at(x, y, '<rect width="32" height="32" fill="#ff4343" opacity=".45"/>')
            )
    for x, y, f, kind in frame.enemies:
        if f == floor:
            layers.append(_at(x, y, _icon(kind)))
    for x, y, f in frame.bullets:
        if f == floor:
            layers.append(
                _at(
                    x,
                    y,
                    '<circle cx="16" cy="16" r="5" fill="#fff" stroke="#ff4949" stroke-width="3"/>',
                )
            )
    x, y, f = frame.position
    if floor == f:
        # Leave part of the underlying start, stair or goal visible.
        marker = (
            _AGENT
            if grid[y][x] == Tile.FLOOR
            else f'<g transform="translate(14 14) scale(.68)">{_AGENT}</g>'
        )
        layers.append(_at(x, y, marker))
    return "".join(layers) + "</svg>"


def _image(svg, label):
    data = b64encode(svg.encode()).decode("ascii")
    return f'<img alt="{label}" src="data:image/svg+xml;base64,{data}">'


def _legend(path, patrols):
    entries = [("Agent", _AGENT)]
    entries.extend((v[0], _icon(k)) for k, v in _SYMBOLS.items())
    entries.extend((v[0], _icon(k)) for k, v in _ENEMIES.items())
    if path:
        entries.append(
            (
                "Đường giải tĩnh",
                f'<path d="M2 16H30" stroke="{_ROUTE}" stroke-width="5"/>',
            )
        )
    if patrols:
        entries.append(("Mốc tuần tra", _patrol_overlay([(0, 0)])))
    items = []
    for label, art in entries:
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">{art}</svg>'
        items.append(f"<span>{_image(svg, '')}{label}</span>")
    return "".join(items)


def board_html(frame, start, goal, path=(), patrols=()):
    """Create a responsive board, showing the starting floor first."""
    cards = []
    levels = range(len(frame.floors))
    if start[2] > goal[2]:
        levels = reversed(levels)
    for f in levels:
        labels = []
        if f == start[2]:
            labels.append("Xuất phát")
        if f == goal[2]:
            labels.append("Đích")
        state = ' class="here"' if f == frame.position[2] else ""
        image = _image(floor_svg(frame, f, path, patrols), f"Bản đồ tầng {f}")
        cards.append(
            f"<section{state}><header>Tầng {f}<small>{' · '.join(labels)}</small></header>{image}</section>"
        )
    return f"""<style>
.mfm-viewer {{background:#17263a; padding:16px; border-radius:16px; color:#f6f9ff}}
.mfm-viewer .floors {{display:flex; flex-wrap:wrap; justify-content:center; gap:12px}}
.mfm-viewer section {{flex:1 1 min(230px,100%); max-width:450px; min-width:0; background:#0f1b2c; border:1px solid #435468; border-radius:12px}}
.mfm-viewer section.here {{border-color:#53efd1}}
.mfm-viewer header {{padding:10px 14px 2px; display:flex; justify-content:space-between; align-items:center; font-weight:600; color:#eff4ff}}
.mfm-viewer .here header {{color:#53efd1}}
.mfm-viewer small {{font-size:12px; font-weight:400; color:#bbcbde}}
.mfm-viewer img {{width:100%; display:block}}
.mfm-viewer .legend {{display:flex; flex-wrap:wrap; justify-content:center; gap:6px 16px; margin-top:14px}}
.mfm-viewer .legend span {{display:flex; align-items:center; gap:5px; font-size:13px; color:#e2e8f0}}
.mfm-viewer .legend img {{width:20px; height:20px}}
</style><div class="mfm-viewer"><div class="floors">{"".join(cards)}</div><div class="legend">{_legend(path, patrols)}</div></div>"""

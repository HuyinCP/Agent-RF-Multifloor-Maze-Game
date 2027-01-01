"""Translate the shared CLI and Streamlit options into a map config."""


def parse_enemies(s: str, n_floors: int):
    """Parse chuỗi dạng 'patrol:0,chaser:1,sniper:0' -> list dict {type, floor}."""
    if not s or not s.strip():
        return []
    out = []
    for part in s.strip().split(","):
        part = part.strip()
        if ":" in part:
            typ, floor = part.split(":", 1)
            floor = int(floor)
        else:
            typ, floor = part, 0
        typ = typ.strip().lower()
        if typ not in ("patrol", "chaser", "sniper"):
            continue
        if 0 <= floor < n_floors:
            out.append({"type": typ, "floor": floor})
    return out


def build_custom_config(args):
    """Tạo config env từ args (tương thích CURRICULUM trong mfm.env)."""
    nf = max(1, args.n_floors)
    w = max(5, args.width)
    h = max(5, args.height)
    enemies = parse_enemies(args.enemies or "", nf)
    locks = []
    for i in range(args.locks):
        f = min(i, nf - 1)
        locks.append({"k": f, "d": f})

    cfg = {
        "name": args.name or "Custom",
        "width": w,
        "height": h,
        "n_floors": nf,
        "max_steps": args.max_steps or (w * h * 2 + nf * 50),
        "agent_hp": args.agent_hp,
        "agent_ammo": args.agent_ammo,
        "agent_max_ammo": max(args.agent_ammo, 5) if args.agent_ammo else 0,
        "agent_stamina": args.agent_stamina,
        "n_traps": args.traps,
        "n_health": args.health,
        "n_ammo": args.ammo,
        "enemies": enemies,
        "locks": locks,
        "start_floor": min(args.start_floor, nf - 1),
        "goal_floor": min(args.goal_floor, nf - 1),
    }
    return cfg

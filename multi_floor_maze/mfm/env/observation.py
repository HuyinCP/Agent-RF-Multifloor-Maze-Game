"""Local visual channels and normalized state vector."""

import numpy as np

from mfm.env.tiles import Tile

N_CHANNELS = 16
N_VEC = 15


def build_observation(
    grid, agent, enemies, bpos, lasers, nf, target_3d, max_steps, vr=4
):
    """Build (16, V, V) visual + (15,) vector observation."""
    vs = 2 * vr + 1
    h, w = grid.shape
    obs = np.zeros((N_CHANNELS, vs, vs), dtype=np.float32)

    for dy in range(-vr, vr + 1):
        for dx in range(-vr, vr + 1):
            gx, gy = agent.x + dx, agent.y + dy
            oy, ox = dy + vr, dx + vr
            if 0 <= gx < w and 0 <= gy < h:
                t = int(grid[gy][gx])
                ch_map = {
                    int(Tile.WALL): 0,
                    int(Tile.TRAP): 1,
                    int(Tile.DOOR): 2,
                    int(Tile.STAIR_UP): 3,
                    int(Tile.STAIR_DOWN): 4,
                    int(Tile.GOAL): 5,
                    int(Tile.KEY): 6,
                    int(Tile.HEALTH_PACK): 7,
                    int(Tile.AMMO_PACK): 8,
                }
                if t in ch_map:
                    obs[ch_map[t]][oy][ox] = 1.0
                if (gx, gy, agent.floor) in agent.visited:
                    obs[15][oy][ox] = 1.0
            else:
                obs[0][oy][ox] = 1.0

    obs[9][vr][vr] = 1.0

    ETYPE_CH = {"patrol": 10, "chaser": 11, "sniper": 12}
    min_enemy_dist = float("inf")
    for e in enemies:
        if e.alive and e.floor == agent.floor:
            ed = abs(e.x - agent.x) + abs(e.y - agent.y)
            min_enemy_dist = min(min_enemy_dist, ed)
            ox, oy = e.x - agent.x + vr, e.y - agent.y + vr
            if 0 <= ox < vs and 0 <= oy < vs:
                ch = ETYPE_CH.get(e.etype, 10)
                obs[ch][oy][ox] = 1.0

    for bx, by, owner in bpos:
        ox, oy = bx - agent.x + vr, by - agent.y + vr
        if 0 <= ox < vs and 0 <= oy < vs:
            obs[13][oy][ox] = 1.0
    for lx, ly in lasers:
        ox, oy = lx - agent.x + vr, ly - agent.y + vr
        if 0 <= ox < vs and 0 <= oy < vs:
            obs[14][oy][ox] = 1.0

    gx, gy, gf = target_3d
    if gf == agent.floor:
        ref_x, ref_y = gx, gy
    else:
        target_stair = Tile.STAIR_UP if gf > agent.floor else Tile.STAIR_DOWN
        best_d, ref_x, ref_y = float("inf"), agent.x, agent.y
        for sy in range(h):
            for sx in range(w):
                if int(grid[sy][sx]) == int(target_stair):
                    d = abs(sx - agent.x) + abs(sy - agent.y)
                    if d < best_d:
                        best_d, ref_x, ref_y = d, sx, sy

    local_visited_density = float(obs[15].mean() * 2.0 - 1.0)
    enemy_prox = (
        -1.0
        if min_enemy_dist == float("inf")
        else (1.0 - min_enemy_dist / max(1, h + w)) * 2.0 - 1.0
    )
    time_rem = (1.0 - agent.steps / max(1, max_steps)) * 2.0 - 1.0
    cur_tile = int(grid[agent.y][agent.x])
    on_stair = 1.0 if cur_tile in (Tile.STAIR_UP, Tile.STAIR_DOWN) else -1.0
    floor_ratio = (agent.floor / max(1, nf - 1) if nf > 1 else 0.0) * 2.0 - 1.0
    key_ratio = (agent.keys / max(1, agent.keys, 1)) * 2.0 - 1.0

    vec = np.array(
        [
            (agent.hp / max(1, agent.max_hp)) * 2.0 - 1.0,
            (agent.ammo / max(1, agent.max_ammo)) * 2.0 - 1.0,
            (agent.stamina / max(1, agent.max_stamina)) * 2.0 - 1.0,
            np.clip(key_ratio, -1.0, 1.0),
            np.clip((agent.noise_level / 10.0) * 2.0 - 1.0, -1.0, 1.0),
            np.clip(floor_ratio, -1.0, 1.0),
            float(np.sign(ref_x - agent.x)),
            float(np.sign(ref_y - agent.y)),
            float(np.sign(gf - agent.floor)),
            float(agent.last_dir[0]),
            float(agent.last_dir[1]),
            np.clip(time_rem, -1.0, 1.0),
            np.clip(local_visited_density, -1.0, 1.0),
            on_stair,
            np.clip(enemy_prox, -1.0, 1.0),
        ],
        dtype=np.float32,
    )
    return obs, vec

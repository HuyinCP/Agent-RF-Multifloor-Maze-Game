"""Gymnasium episode lifecycle and reward accounting."""

import copy
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mfm.config.rewards import DEFAULT_REWARDS
from mfm.dataset.sampling import ScenarioSource
from mfm.dataset.schema import Scenario
from mfm.entities.agent import AgentState
from mfm.entities.enemies import ChaserEnemy, PatrolEnemy, SniperEnemy
from mfm.env.navigation import compute_distance, dynamic_goal
from mfm.env.observation import N_CHANNELS, N_VEC, build_observation
from mfm.env.rules import outcome
from mfm.env.tiles import DIR_DELTA, Tile
from mfm.generation.enemies import spawn_enemies, validate_enemies
from mfm.generation.generator import ProceduralMapGenerator
from mfm.generation.validation import bfs_reachable_set
from mfm.mechanics.ballistics import BallisticsEngine
from mfm.mechanics.stealth import StealthSystem
from mfm.solvers.state_space import StaticMaze


class MazeEnv(gym.Env):
    """Coordinate movement, combat, observations and rewards on a multi-floor map."""

    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"]}
    REWARD = DEFAULT_REWARDS

    def __init__(
        self,
        config=None,
        render_mode="rgb_array",
        *,
        map_mode=None,
        dataset=None,
        split=None,
        level=None,
        scenario_id=None,
        max_per_level=None,
    ):
        super().__init__()
        self.map_mode = map_mode or (
            "fixed"
            if scenario_id
            else "dataset"
            if dataset is not None
            else "procedural"
        )
        self.source = None
        if self.map_mode == "procedural":
            if any(value is not None for value in (dataset, split, level, scenario_id)):
                raise ValueError("Procedural generation uses config only")
        elif self.map_mode in ("fixed", "dataset"):
            if (self.map_mode == "fixed") != (scenario_id is not None):
                raise ValueError("Use scenario_id only with fixed mode")
            if config is not None and any(key != "rewards" for key in config):
                raise ValueError(
                    "Dataset scenarios own their game configuration. Only rewards may be overridden."
                )
            if self.map_mode == "dataset" and split is None:
                split = "train"
            self.source = ScenarioSource(
                dataset if dataset is not None else "maze_v1",
                split,
                level,
                scenario_id,
                max_per_level=max_per_level,
            )
        else:
            raise ValueError(f"Unknown map_mode: {self.map_mode}")
        self._base_config = copy.deepcopy(config or {})
        self.cfg = self._base_config
        self.scenario_id = None
        self.layout_id = None
        self.level = None
        self.outcome = "continue"
        self.render_mode = render_mode
        self.vr = self.cfg.get("view_radius", 4)
        vs = 2 * self.vr + 1
        self.observation_space = spaces.Dict(
            {
                "visual": spaces.Box(0, 1, (N_CHANNELS, vs, vs), np.float32),
                "vector": spaces.Box(-1, 1, (N_VEC,), np.float32),
            }
        )
        self.action_space = spaces.Discrete(10)
        self.R = copy.deepcopy(self.REWARD)
        self.R.update(self.cfg.get("rewards", {}))
        self.max_steps = self.cfg.get("max_steps", 200)
        self.floors = None
        self.agent = None
        self.enemies = []
        self.goal = (0, 0, 0)
        self.done = False
        self.win = False
        self.total_reward = 0
        self._lasers = []
        self._cached_dist = None
        self._cached_goal = None
        self.max_theoretical_reward = 0.0

    def _estimate_reward_upper_bound(self, map_data):
        """Ước lượng upper bound reward có thể lấy được trên map này.

        Bỏ qua penalty bước đi / trap / đạn, chỉ cộng:
        - reward goal
        - reward nhặt key / máu / đạn
        - reward stairs (mỗi ô cầu thang)
        - reward explore cho mọi ô có thể ghé qua (bfs không chặn cửa)
        """
        floors = map_data["floors"]
        sx, sy, sf = map_data["start"]
        goal = map_data["goal"]
        reachable = bfs_reachable_set(floors, (sx, sy, sf), set())
        tiles = set(reachable)
        R = self.R
        val = 0.0
        for x, y, f in tiles:
            t = int(floors[f][y][x])
            if t == int(Tile.KEY):
                val += R.get("key", 0.0)
            elif t == int(Tile.HEALTH_PACK):
                val += R.get("hp", 0.0)
            elif t == int(Tile.AMMO_PACK):
                val += R.get("ammo", 0.0)
            elif t in (int(Tile.STAIR_UP), int(Tile.STAIR_DOWN)):
                val += R.get("stairs", 0.0)
            elif t == int(Tile.GOAL):
                val += R.get("goal", 0.0)
        val += R.get("explore", 0.0) * len(tiles)
        # đảm bảo goal nếu reachable thì đã tính
        if goal not in tiles:
            gx, gy, gf = goal
            if (
                0 <= gf < len(floors)
                and 0 <= gy < floors[gf].shape[0]
                and 0 <= gx < floors[gf].shape[1]
                and int(floors[gf][gy][gx]) == int(Tile.GOAL)
            ):
                val += R.get("goal", 0.0)
        return float(val)

    def _dynamic_goal(self):
        return dynamic_goal(self.agent, self.floors, self.goal)

    def _update_distance_cache(self, force=False):
        if force:
            self._maze = StaticMaze(self.floors)
            self._distance_cache = {}
        state = (self.agent.x, self.agent.y, self.agent.floor, self.agent.keys)
        if state not in self._distance_cache:
            target = self._dynamic_goal()
            distance = compute_distance(self.agent, self.floors, target, self._maze)
            self._distance_cache[state] = target, distance
        self._cached_goal, self._cached_dist = self._distance_cache[state]

    def reset(self, *, seed=None, options=None):
        """Restore a new copy of one scenario, or generate a seeded procedural map."""
        super().reset(seed=seed)
        options = options or {}
        overrides = {"scenario", "scenario_id", "map_data"}.intersection(options)
        if len(overrides) > 1:
            raise ValueError("Choose only one map source per reset")
        scenario = None
        if self.source is not None:
            if overrides - {"scenario_id"}:
                raise ValueError("Cannot bypass a dataset split with an external map")
            scenario = self.source.next(seed, options.get("scenario_id"))
        elif "scenario_id" in options:
            raise ValueError("scenario_id requires a dataset")
        elif "scenario" in options:
            scenario = options["scenario"]
            if not isinstance(scenario, Scenario):
                raise TypeError("options['scenario'] must be a Scenario")
        self.scenario_id = self.layout_id = self.level = None
        self.cfg = self._base_config
        if scenario is not None:
            self.cfg = copy.deepcopy(scenario.config)
            if self.cfg.get("view_radius", 4) != self.vr:
                raise ValueError("Scenario view radius differs from observation space")
            self.scenario_id = scenario.scenario_id
            self.layout_id = scenario.layout_id
            self.level = scenario.level
            md = scenario.map_data
            spawns = scenario.enemies
            validate_enemies(md, self.cfg, spawns)
        else:
            map_seed = (
                int(seed) if seed is not None else int(self.np_random.integers(2**63))
            )
            md = (
                options["map_data"]
                if "map_data" in options
                else ProceduralMapGenerator(map_seed).generate(self.cfg)
            )
            spawns = spawn_enemies(md, self.cfg, map_seed)
        self.R = {
            **self.REWARD,
            **self.cfg.get("rewards", {}),
            **self._base_config.get("rewards", {}),
        }
        self.max_steps = self.cfg.get("max_steps", 200)
        self.outcome = "continue"
        # estimate trước khi copy floors (dùng cho phân tích / baseline)
        self.max_theoretical_reward = self._estimate_reward_upper_bound(md)
        self.floors = [g.copy() for g in md["floors"]]
        self.nf = md["n_floors"]
        self.mw, self.mh = md["width"], md["height"]
        sx, sy, sf = md["start"]
        self.goal = tuple(md["goal"])

        hp = self.cfg.get("agent_hp", 3)
        ammo = self.cfg.get("agent_ammo", 3)
        stam = self.cfg.get("agent_stamina", 3)
        self.agent = AgentState(sx, sy, sf, hp, ammo, stam)
        self.agent.max_ammo = self.cfg.get("agent_max_ammo", 5)

        self.enemies = []
        for spawn in spawns:
            position = spawn["x"], spawn["y"], spawn["floor"]
            if spawn["type"] == "patrol":
                enemy = PatrolEnemy(
                    *position, waypoints=[tuple(p) for p in spawn["waypoints"]]
                )
            elif spawn["type"] == "chaser":
                enemy = ChaserEnemy(*position)
            elif spawn["type"] == "sniper":
                enemy = SniperEnemy(*position)
            else:
                raise ValueError(f"Unknown enemy: {spawn['type']}")
            self.enemies.append(enemy)

        self.ballistics = BallisticsEngine()
        self.stealth = StealthSystem()
        self.done = False
        self.win = False
        self.total_reward = 0
        self.keys_collected = self.doors_opened = self.floor_changes = 0
        self.agent.steps = 0
        self.agent.visited = {(sx, sy, sf)}
        self._lasers = []
        self._update_distance_cache(force=True)

        return self._obs(), self._info()

    def step(self, action):
        if self.done:
            return self._obs(), 0.0, True, False, self._info()

        old_goal, dist_old = self._cached_goal, self._cached_dist
        old_floor = self.agent.floor
        self.agent.old_x, self.agent.old_y = self.agent.x, self.agent.y

        a = int(action)
        if not self.action_space.contains(a):
            raise ValueError(f"Unknown action: {action}")
        self.agent.steps += 1
        r = self.R["step"]
        g = self.floors[self.agent.floor]
        self.stealth.calc(a, self.agent)
        key_door_changed = False

        if a in (0, 1, 2, 3):
            dx, dy = DIR_DELTA[a]
            self.agent.last_dir = (dx, dy)
            mr, kdc = self._try_move(self.agent.x + dx, self.agent.y + dy)
            r += mr
            key_door_changed = kdc
        elif 4 <= a <= 7:
            dx, dy = DIR_DELTA[a - 4]
            self.agent.last_dir = (dx, dy)
            if self.agent.use_ammo():
                r += self.R["shoot"]
                self.ballistics.fire(
                    self.agent.x,
                    self.agent.y,
                    self.agent.floor,
                    dx,
                    dy,
                    "agent",
                    self.cfg.get("ricochet", 0),
                )
            else:
                r += self.R["wall"]
        elif a == 8:
            if self.agent.use_stamina():
                dx, dy = self.agent.last_dir
                for _ in range(2):
                    nx, ny = self.agent.x + dx, self.agent.y + dy
                    mr, kdc = self._try_move(nx, ny)
                    r += mr
                    key_door_changed = key_door_changed or kdc
                    # Resolve traps and goal contact on each tile crossed by a dash.
                    if (
                        (self.agent.x, self.agent.y) != (nx, ny)
                        or not self.agent.alive
                        or (nx, ny, self.agent.floor) == self.goal
                    ):
                        break
            else:
                r += self.R["wall"]
        elif a == 9:
            t = g[self.agent.y][self.agent.x]
            if t == Tile.STAIR_UP and self.agent.floor < self.nf - 1:
                self.agent.floor += 1
                pk2 = (self.agent.x, self.agent.y, self.agent.floor)
                if pk2 not in self.agent.visited:
                    r += self.R["stairs"]
            elif t == Tile.STAIR_DOWN and self.agent.floor > 0:
                self.agent.floor -= 1
                pk2 = (self.agent.x, self.agent.y, self.agent.floor)
                if pk2 not in self.agent.visited:
                    r += self.R["stairs"]
            else:
                r += self.R["wall"]

        self.floor_changes += int(old_floor != self.agent.floor)
        pk = (self.agent.x, self.agent.y, self.agent.floor)
        if pk not in self.agent.visited:
            self.agent.visited.add(pk)
            r += self.R["explore"]

        # Approach reward: use cached distance, only recompute when needed
        self._update_distance_cache(force=key_door_changed)
        dist_new = self._cached_dist
        approach = 0.0
        # Exact potential difference prevents dash-away/walk-back reward farming.
        if old_goal == self._cached_goal and dist_old is not None and dist_new is not None:
            approach = self.R["approach"] * float(dist_old - dist_new)
            r += approach

        for ev, _ in self.ballistics.update(self.floors, self.enemies, self.agent):
            if ev == "kill":
                r += self.R["kill"]
            elif ev == "agent_hit":
                self.agent.damage(1)
                r += self.R["dmg"]

        self._lasers = []
        npos = self.stealth.npos
        for e in self.enemies:
            eg = self.floors[e.floor] if e.floor < self.nf else g
            if isinstance(e, SniperEnemy):
                proj = e.update(
                    eg,
                    (self.agent.x, self.agent.y),
                    self.agent.floor,
                    self.agent.noise_level,
                    npos,
                )
                if proj:
                    self.ballistics.add(proj)
                self._lasers.extend(e.laser_path)
            else:
                e.update(
                    eg,
                    (self.agent.x, self.agent.y),
                    self.agent.floor,
                    self.agent.noise_level,
                    npos,
                )

        for e in self.enemies:
            if (
                e.alive
                and e.floor == self.agent.floor
                and abs(e.x - self.agent.x) + abs(e.y - self.agent.y) <= 1
                and hasattr(e, "state")
                and e.state in ("investigate", "chase")
            ):
                self.agent.damage(1)
                r += self.R["dmg"]

        if self.agent.steps % 5 == 0:
            self.agent.regen_stamina()
        self.stealth.decay(self.agent)

        self.outcome = outcome(self.agent, self.goal, self.max_steps)
        self.win = self.outcome == "win"
        self.done = self.outcome != "continue"
        if self.done:
            r += self.R["goal" if self.win else self.outcome]
        self.total_reward += r
        return self._obs(), float(r), self.done, False, dict(self._info(), approach_reward=float(approach))

    def _try_move(self, nx, ny):
        """Returns (reward, key_door_changed)."""
        g = self.floors[self.agent.floor]
        h, w = g.shape
        if not (0 <= nx < w and 0 <= ny < h):
            return self.R["wall"], False
        t = int(g[ny][nx])
        if t == Tile.WALL:
            return self.R["wall"], False
        if t == Tile.DOOR:
            if self.agent.keys > 0:
                self.doors_opened += 1
                self.agent.keys -= 1
                g[ny][nx] = Tile.FLOOR
                self.agent.x, self.agent.y = nx, ny
                return self.R["door"], True
            return self.R["door_lk"], False
        self.agent.x, self.agent.y = nx, ny
        rv = 0.0
        kdc = False
        if t == Tile.TRAP:
            self.agent.damage(1)
            rv += self.R["trap"]
        elif t == Tile.KEY:
            self.keys_collected += 1
            self.agent.keys += 1
            g[ny][nx] = Tile.FLOOR
            rv += self.R["key"]
            kdc = True
        elif t == Tile.HEALTH_PACK:
            self.agent.heal(1)
            g[ny][nx] = Tile.FLOOR
            rv += self.R["hp"]
        elif t == Tile.AMMO_PACK:
            self.agent.add_ammo(2)
            g[ny][nx] = Tile.FLOOR
            rv += self.R["ammo"]
        return rv, kdc

    def _walk(self, nx, ny):
        g = self.floors[self.agent.floor]
        h, w = g.shape
        if not (0 <= nx < w and 0 <= ny < h):
            return False
        return int(g[ny][nx]) not in (Tile.WALL, Tile.DOOR)

    def _obs(self):
        g = self.floors[self.agent.floor]
        bp = self.ballistics.positions(self.agent.floor)
        dg = self._cached_goal
        v, vec = build_observation(
            g,
            self.agent,
            self.enemies,
            bp,
            self._lasers,
            self.nf,
            dg,
            self.max_steps,
            self.vr,
        )
        return {"visual": v, "vector": vec}

    def _info(self):
        return {
            "win": self.win,
            "outcome": self.outcome,
            "scenario_id": self.scenario_id,
            "layout_id": self.layout_id,
            "level": self.level,
            "split": self.source.split if self.source else None,
            "steps": self.agent.steps,
            "hp": self.agent.hp,
            "ammo": self.agent.ammo,
            "floor": self.agent.floor,
            "keys": self.agent.keys,
            "total_reward": self.total_reward,
            "enemies_alive": sum(1 for e in self.enemies if e.alive),
            "keys_collected": self.keys_collected,
            "doors_opened": self.doors_opened,
            "floor_changes": self.floor_changes,
            "explored": len(self.agent.visited),
            "max_theoretical_reward": getattr(self, "max_theoretical_reward", None),
        }

"""Public imports retained for applications and research notebooks."""

from importlib import import_module

from mfm.config.curriculum import CURRICULUM
from mfm.env.observation import N_CHANNELS, N_VEC
from mfm.env.tiles import DIR_DELTA, Tile

# These modules import env.tiles themselves. Loading them on demand lets
# callers import a generator or an entity without a circular dependency.
_MODULES = {
    "MazeEnv": "mfm.env.maze_env",
    "ProceduralMapGenerator": "mfm.generation.generator",
    "SniperEnemy": "mfm.entities.enemies",
    "PatrolEnemy": "mfm.entities.enemies",
    "ChaserEnemy": "mfm.entities.enemies",
    "AgentState": "mfm.entities.agent",
    "Projectile": "mfm.entities.projectile",
    "BallisticsEngine": "mfm.mechanics.ballistics",
    "StealthSystem": "mfm.mechanics.stealth",
}
__all__ = [
    "CURRICULUM",
    "DIR_DELTA",
    "N_CHANNELS",
    "N_VEC",
    "AgentState",
    "BallisticsEngine",
    "ChaserEnemy",
    "MazeEnv",
    "PatrolEnemy",
    "ProceduralMapGenerator",
    "Projectile",
    "SniperEnemy",
    "StealthSystem",
    "Tile",
]


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    return getattr(import_module(_MODULES[name]), name)

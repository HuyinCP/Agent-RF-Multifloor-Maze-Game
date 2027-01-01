"""Default reward coefficients, overridable per environment."""

DEFAULT_REWARDS = {
    "step": -0.02,
    "wall": -0.12,
    "goal": 25.0,
    "key": 2.5,
    "door": 3.5,
    "door_lk": -0.15,
    "kill": 1.25,
    "dmg": -2.0,
    "timeout": -5.0,
    "death": -18.0,
    "stairs": 0.75,
    "explore": 0.05,
    "trap": -2.5,
    "hp": 0.75,
    "ammo": 0.50,
    "approach": 0.10,
    "shoot": -0.04,
}

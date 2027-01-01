"""A successful replay certifies a feasible scenario, not an optimal policy."""

from mfm.env.maze_env import MazeEnv
from mfm.env.tiles import DIR_DELTA


def _adjacent_shot(env):
    """Try to remove an adjacent enemy before continuing the static route."""
    player = env.agent
    if player.ammo:
        for enemy in env.enemies:
            if enemy.alive and enemy.floor == player.floor:
                delta = enemy.x - player.x, enemy.y - player.y
                for action, step in DIR_DELTA.items():
                    if step == delta:
                        return action + 4
    return None


def find_witness(scenario, route):
    """Try walking, then defensive fire. Failure only means unverified."""
    env = MazeEnv(config=scenario.config)
    for defend in [False, True] if scenario.enemies else [False]:
        env.reset(options={"scenario": scenario})
        actions = []
        i = 0
        while i < len(route) and not env.done:
            action = _adjacent_shot(env) if defend else None
            if action is None:
                action = route[i]
                i += 1
            env.step(action)
            actions.append(action)
        if env.win:
            return actions
    return None


def verify_replay(scenario):
    """Reject truncated proofs, trailing actions or episodes that do not end in a win."""
    env = MazeEnv(config=scenario.config)
    obs, _ = env.reset(options={"scenario": scenario})
    if not env.observation_space.contains(obs):
        raise ValueError("Initial observation outside its declared space")
    for action in scenario.solution:
        if env.done:
            raise ValueError("Actions after episode end")
        obs, _, _, _, _ = env.step(action)
        if not env.observation_space.contains(obs):
            raise ValueError("Observation outside its declared space")
    if not env.win or not env.agent.alive:
        raise ValueError(f"No winning replay for {scenario.scenario_id}: {env.outcome}")

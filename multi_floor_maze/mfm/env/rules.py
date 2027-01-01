"""Shared game rules for the environment and recorded replays."""

RULES_VERSION = 1


def outcome(agent, goal, max_steps):
    """Resolve simultaneous events after combat. A win requires a living agent."""
    if not agent.alive:
        return "death"
    if (agent.x, agent.y, agent.floor) == goal:
        return "win"
    if agent.steps >= max_steps:
        return "timeout"
    return "continue"

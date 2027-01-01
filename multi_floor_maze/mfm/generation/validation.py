"""Legacy generation and notebook interfaces for geometric reachability."""

from mfm.solvers.state_space import StaticMaze
from mfm.validation.maps import validate

__all__ = ["bfs_multi", "bfs_reachable_set", "validate"]


def bfs_reachable_set(floors, start, block_types):
    """Cells reachable when treating block_types as walls."""
    return set(StaticMaze(floors).distances(tuple(start), block_types))


def bfs_multi(floors, start, goal):
    """Distance ignoring door requirements. For the puzzle, use state_space.solve."""
    return StaticMaze(floors).distances(tuple(start)).get(tuple(goal), -1)

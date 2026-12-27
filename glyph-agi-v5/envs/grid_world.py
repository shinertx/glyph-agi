"""
Domain A: Grid World
Standard directional navigation. Sensors: free_right, free_down, etc.
Actions: right, down, up, left.
"""
from typing import List, Optional, Tuple
from core.schema_vocab import Binding


# The binding maps abstract schema slots to grid-specific sensors/actions.
# Slot convention: s0=primary_clear, s1=secondary_clear, s2=tertiary_clear, s3=fallback_clear
#                  a0=primary_move,  a1=secondary_move,  a2=tertiary_move,  a3=fallback_move
GRID_BINDING = Binding(
    name="grid",
    sensors={"_s0": "free_right", "_s1": "free_down", "_s2": "free_up", "_s3": "free_left"},
    actions={"_a0": "right", "_a1": "down", "_a2": "up", "_a3": "left"},
)


class GridWorld:
    DOMAIN = "grid"

    def __init__(self, layout: List[List[int]], start: Tuple[int, int] = (0, 0)):
        self.grid = [row[:] for row in layout]
        self.pos = list(start)
        self.start = start
        self.goal = self._find(2)

    def _find(self, val):
        for r in range(len(self.grid)):
            for c in range(len(self.grid[r])):
                if self.grid[r][c] == val:
                    return (r, c)
        return None

    def _peek(self, direction):
        r, c = self.pos
        if direction == "right":  c += 1
        elif direction == "down": r += 1
        elif direction == "up":   r -= 1
        elif direction == "left": c -= 1
        else: return -1
        if 0 <= r < len(self.grid) and 0 <= c < len(self.grid[0]):
            return self.grid[r][c]
        return -1

    def sense(self, sensor_name):
        parts = sensor_name.split("_", 1)
        if len(parts) != 2:
            return False
        st, d = parts
        cell = self._peek(d)
        if st == "free":    return cell in (0, 2)
        if st == "wall":    return cell == 1
        if st == "blocked": return cell in (1, -1)
        return False

    def act(self, direction):
        r, c = self.pos
        if direction == "right":  c += 1
        elif direction == "down": r += 1
        elif direction == "up":   r -= 1
        elif direction == "left": c -= 1
        else: raise Exception(f"UNKNOWN:{direction}")
        if 0 <= r < len(self.grid) and 0 <= c < len(self.grid[0]):
            if self.grid[r][c] == 1:
                raise Exception("COLLISION")
            self.pos = [r, c]
            return
        raise Exception("BOUNDARY")

    def is_solved(self):
        return self.grid[self.pos[0]][self.pos[1]] == 2

    def manhattan_to_goal(self):
        if self.goal is None: return float("inf")
        return abs(self.pos[0] - self.goal[0]) + abs(self.pos[1] - self.goal[1])


# Curriculum: goal is always reachable, walls force detours
GRID_TRAIN = [
    {"layout": [[0, 1, 2], [0, 0, 0]], "start": (0, 0)},
    {"layout": [[0, 0, 0], [1, 1, 0], [0, 0, 2]], "start": (0, 0)},
    {"layout": [[0, 1, 0], [0, 0, 2]], "start": (0, 0)},
    {"layout": [[0, 1, 0, 0], [0, 0, 0, 2]], "start": (0, 0)},
    {"layout": [[0, 0, 1, 0], [0, 0, 0, 2]], "start": (0, 0)},
]

GRID_HOLDOUT = [
    {"layout": [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]], "start": (0, 0)},
    {"layout": [[0, 0, 0, 0, 0], [1, 1, 1, 1, 0], [0, 0, 0, 0, 2]], "start": (0, 0)},
    {"layout": [[0, 0, 2]], "start": (0, 0)},
]


def make_grid_factories(envs):
    return [lambda e=env: GridWorld(e["layout"], e["start"]) for env in envs]

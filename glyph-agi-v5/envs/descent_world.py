"""
Domain B: Descent World
Navigate downward through platforms. Start at top, reach bottom.

COMPLETELY DIFFERENT interface from Grid World:
  Sensors: gap_below, gap_right, gap_left, gap_above
  Actions: drop, slide_right, slide_left, climb

Grid world navigates RIGHT through WALLS.
Descent world navigates DOWN through PLATFORMS.
Different spatial orientation, different terminology, different mental model.
Same underlying abstract structure: "check primary path, detour if blocked."

The grid encoding is transposed: what grid world calls "right" (moving
along the primary axis toward goal), descent world calls "drop" (moving
down toward the bottom). This is NOT just renaming — the spatial model
is rotated 90 degrees.
"""
from typing import List, Optional, Tuple
from core.schema_vocab import Binding


# Descent binding: primary = DOWN (toward goal at bottom)
DESCENT_BINDING = Binding(
    name="descent",
    sensors={"_s0": "gap_below", "_s1": "gap_right", "_s2": "gap_left", "_s3": "gap_above"},
    actions={"_a0": "drop", "_a1": "slide_right", "_a2": "slide_left", "_a3": "climb"},
)


class DescentWorld:
    """
    A vertical world. Platforms (1) block downward movement.
    Goal (2) is at the bottom. You descend through gaps in platforms.
    
    Grid encoding:
      0 = air (passable)
      1 = platform (impassable)
      2 = exit (goal)
    
    Coordinate system: row 0 = top, row N = bottom.
    Primary direction: DOWN (toward goal).
    """
    DOMAIN = "descent"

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

    def _peek_cell(self, dr, dc) -> int:
        r, c = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= r < len(self.grid) and 0 <= c < len(self.grid[0]):
            return self.grid[r][c]
        return -1

    def sense(self, sensor_name: str) -> bool:
        """
        Descent-specific sensors. No 'free_right' here.
        gap_below:  can you drop down?
        gap_right:  can you slide right?
        gap_left:   can you slide left?
        gap_above:  can you climb up?
        """
        if sensor_name == "gap_below":
            cell = self._peek_cell(1, 0)
            return cell in (0, 2)
        elif sensor_name == "gap_right":
            cell = self._peek_cell(0, 1)
            return cell in (0, 2)
        elif sensor_name == "gap_left":
            cell = self._peek_cell(0, -1)
            return cell in (0, 2)
        elif sensor_name == "gap_above":
            cell = self._peek_cell(-1, 0)
            return cell in (0, 2)
        return False

    def act(self, action: str):
        """
        Descent-specific actions. No 'right' or 'down' here.
        drop:        move down one row
        slide_right: move right one column
        slide_left:  move left one column
        climb:       move up one row
        """
        dr, dc = 0, 0
        if action == "drop":        dr = 1
        elif action == "slide_right": dc = 1
        elif action == "slide_left":  dc = -1
        elif action == "climb":      dr = -1
        else: raise Exception(f"UNKNOWN:{action}")

        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= nr < len(self.grid) and 0 <= nc < len(self.grid[0]):
            if self.grid[nr][nc] == 1:
                raise Exception("PLATFORM")
            self.pos = [nr, nc]
            return
        raise Exception("BOUNDARY")

    def is_solved(self):
        return self.grid[self.pos[0]][self.pos[1]] == 2

    def manhattan_to_goal(self):
        if self.goal is None: return float("inf")
        return abs(self.pos[0] - self.goal[0]) + abs(self.pos[1] - self.goal[1])


def render_descent(layout, start=(0, 0)):
    symbols = {0: ".", 1: "=", 2: "X"}  # = for platforms, X for exit
    lines = []
    for r, row in enumerate(layout):
        cells = []
        for c, val in enumerate(row):
            if (r, c) == start:
                cells.append("@")
            else:
                cells.append(symbols.get(val, "?"))
        lines.append("  ".join(cells))
    return "\n".join(f"    {l}" for l in lines)


# Descent curriculum: platforms with gaps, exit at bottom
# These are NOT just rotated grid worlds — the structure is different
# (horizontal platform bands with single gaps, not scattered walls)

DESCENT_TRAIN = [
    # D0: simple drop
    #  @  .  .
    #  .  .  .
    #  .  .  X
    {"layout": [[0, 0, 0],
                [0, 0, 0],
                [0, 0, 2]], "start": (0, 0)},

    # D1: platform blocks direct drop, slide right to find gap
    #  @  .  .
    #  =  =  .
    #  .  .  X
    {"layout": [[0, 0, 0],
                [1, 1, 0],
                [0, 0, 2]], "start": (0, 0)},

    # D2: platform with gap on left
    #  .  .  @
    #  .  =  =
    #  X  .  .
    {"layout": [[0, 0, 0],
                [0, 1, 1],
                [2, 0, 0]], "start": (0, 2)},

    # D3: two platform layers
    #  @  .  .  .
    #  =  =  =  .
    #  .  .  .  .
    #  .  =  =  =
    #  X  .  .  .
    {"layout": [[0, 0, 0, 0],
                [1, 1, 1, 0],
                [0, 0, 0, 0],
                [0, 1, 1, 1],
                [2, 0, 0, 0]], "start": (0, 0)},

    # D4: zigzag descent
    #  @  .  .
    #  =  .  .
    #  .  .  =
    #  .  =  .
    #  X  .  .
    {"layout": [[0, 0, 0],
                [1, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [2, 0, 0]], "start": (0, 0)},
]

DESCENT_HOLDOUT = [
    # DH0: wide platform
    #  @  .  .  .  .
    #  =  =  =  =  .
    #  .  .  .  .  X
    {"layout": [[0, 0, 0, 0, 0],
                [1, 1, 1, 1, 0],
                [0, 0, 0, 0, 2]], "start": (0, 0)},

    # DH1: three layers
    #  .  .  @
    #  .  =  =
    #  .  .  .
    #  =  =  .
    #  X  .  .
    {"layout": [[0, 0, 0],
                [0, 1, 1],
                [0, 0, 0],
                [1, 1, 0],
                [2, 0, 0]], "start": (0, 2)},

    # DH2: simple
    #  @  .
    #  .  .
    #  .  X
    {"layout": [[0, 0],
                [0, 0],
                [0, 2]], "start": (0, 0)},
]


def make_descent_factories(envs):
    return [lambda e=env: DescentWorld(e["layout"], e["start"]) for env in envs]

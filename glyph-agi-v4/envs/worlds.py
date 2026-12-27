"""
GlyphCode Worlds v4.0 — Environment Generator

Creates random grid worlds for observation. During the observation phase,
these worlds have NO GOALS. They're just spaces with structure (walls,
open areas, corridors) that an agent can move through.

For the transfer test, we add goals to similar structures.
"""
import random
from typing import List, Optional, Tuple


class World:
    """
    A grid world. 0=free, 1=wall, 2=goal.
    During observation phase, there are no 2s — just 0s and 1s.
    """
    
    def __init__(self, grid: List[List[int]], start: Tuple[int, int] = (0, 0)):
        self.grid = [row[:] for row in grid]
        self.pos = list(start)
        self.start = start
        self._goal = self._find(2)

    def _find(self, val) -> Optional[Tuple[int, int]]:
        for r in range(len(self.grid)):
            for c in range(len(self.grid[r])):
                if self.grid[r][c] == val:
                    return (r, c)
        return None

    def _peek(self, direction: str) -> int:
        r, c = self.pos
        if direction == "right":  c += 1
        elif direction == "down": r += 1
        elif direction == "up":   r -= 1
        elif direction == "left": c -= 1
        else: return -1
        if 0 <= r < len(self.grid) and 0 <= c < len(self.grid[0]):
            return self.grid[r][c]
        return -1

    def sense(self, sensor_name: str) -> bool:
        parts = sensor_name.split("_", 1)
        if len(parts) != 2:
            return False
        sense_type, direction = parts
        cell = self._peek(direction)
        if sense_type == "free":    return cell in (0, 2)
        if sense_type == "wall":    return cell == 1
        if sense_type == "goal":    return cell == 2
        if sense_type == "blocked": return cell in (1, -1)
        return False

    def act(self, direction: str):
        r, c = self.pos
        if direction == "right":  c += 1
        elif direction == "down": r += 1
        elif direction == "up":   r -= 1
        elif direction == "left": c -= 1
        else: raise Exception(f"UNKNOWN_DIR:{direction}")
        if 0 <= r < len(self.grid) and 0 <= c < len(self.grid[0]):
            if self.grid[r][c] == 1:
                raise Exception("COLLISION")
            self.pos = [r, c]
            return True
        raise Exception("BOUNDARY")

    def is_solved(self) -> bool:
        if self._goal is None:
            return False  # No goal = never solved (observation mode)
        return self.grid[self.pos[0]][self.pos[1]] == 2

    def manhattan_to_goal(self) -> float:
        if self._goal is None:
            return float("inf")
        return abs(self.pos[0] - self._goal[0]) + abs(self.pos[1] - self._goal[1])


# ═══════════════════════════════════════════════════════════════════════════
#  RANDOM WORLD GENERATORS (NO GOALS)
# ═══════════════════════════════════════════════════════════════════════════

def random_sparse_world(rows=4, cols=5, wall_prob=0.15, seed=None):
    """Open world with scattered walls."""
    if seed is not None:
        random.seed(seed)
    grid = []
    for r in range(rows):
        row = []
        for c in range(cols):
            if r == 0 and c == 0:
                row.append(0)  # start always free
            elif random.random() < wall_prob:
                row.append(1)
            else:
                row.append(0)
        grid.append(row)
    return grid


def random_corridor_world(rows=5, cols=6, seed=None):
    """World with horizontal wall bands, creating corridors."""
    if seed is not None:
        random.seed(seed)
    grid = [[0] * cols for _ in range(rows)]
    # Place 1-2 horizontal wall bands with gaps
    for band_row in range(1, rows - 1, 2):
        gap = random.randint(0, cols - 1)
        for c in range(cols):
            if c != gap:
                grid[band_row][c] = 1
    grid[0][0] = 0  # ensure start is free
    return grid


def random_maze_world(rows=4, cols=5, seed=None):
    """Denser maze-like structure."""
    if seed is not None:
        random.seed(seed)
    grid = [[0] * cols for _ in range(rows)]
    # Place walls at ~30% density, ensuring start is free
    for r in range(rows):
        for c in range(cols):
            if (r, c) != (0, 0) and random.random() < 0.3:
                grid[r][c] = 1
    # Ensure at least one path exists (crude: clear column 0 and last row)
    for r in range(rows):
        if grid[r][0] == 1 and random.random() < 0.5:
            grid[r][0] = 0
    for c in range(cols):
        if grid[rows-1][c] == 1 and random.random() < 0.5:
            grid[rows-1][c] = 0
    return grid


def generate_observation_worlds(n: int = 30, seed_base: int = 42):
    """
    Generate a diverse set of worlds for observation.
    NO GOALS. Just structure.
    """
    worlds = []
    generators = [random_sparse_world, random_corridor_world, random_maze_world]
    sizes = [(3, 4), (4, 5), (5, 6), (4, 7), (6, 6)]
    
    for i in range(n):
        gen = generators[i % len(generators)]
        rows, cols = sizes[i % len(sizes)]
        seed = seed_base + i
        
        if gen == random_corridor_world:
            grid = gen(rows=max(rows, 4), cols=cols, seed=seed)
        else:
            grid = gen(rows=rows, cols=cols, seed=seed)
        
        worlds.append(grid)
    
    return worlds


def add_goal(grid, goal_pos=None):
    """
    Add a goal to an existing world. Used ONLY in the transfer test.
    The observation phase never sees goals.
    """
    new_grid = [row[:] for row in grid]
    if goal_pos:
        r, c = goal_pos
    else:
        # Place goal at bottom-right-ish free cell
        for r in range(len(new_grid) - 1, -1, -1):
            for c in range(len(new_grid[0]) - 1, -1, -1):
                if new_grid[r][c] == 0 and (r, c) != (0, 0):
                    new_grid[r][c] = 2
                    return new_grid
    if 0 <= r < len(new_grid) and 0 <= c < len(new_grid[0]):
        new_grid[r][c] = 2
    return new_grid


def render_grid(grid, start=(0, 0)):
    symbols = {0: ".", 1: "#", 2: "G"}
    lines = []
    for r, row in enumerate(grid):
        cells = []
        for c, val in enumerate(row):
            if (r, c) == start:
                cells.append("S")
            else:
                cells.append(symbols.get(val, "?"))
        lines.append("  ".join(cells))
    return "\n".join(f"    {line}" for line in lines)

"""
GlyphCode Observer v4.0 — Goal-Free Observation

The Observer watches random agents wander through environments and records
what happens. There are no goals, no rewards, no fitness functions.
Just: what does the world look like when things move through it?

A trajectory is a sequence of (sensors, action_taken) pairs.
The sensor readings before each action encode what the agent "saw."
The action encodes what it "did."

These trajectories are the raw material for compression.
"""
import random
from typing import List, Tuple, Dict


# A single step: what sensors read, what action was taken
Step = Tuple[Dict[str, bool], str]
Trajectory = List[Step]

DIRECTIONS = ["right", "down", "up", "left"]
SENSORS = ["free_right", "free_down", "free_up", "free_left"]


def read_sensors(env) -> Dict[str, bool]:
    """Read all sensors from the environment."""
    return {s: env.sense(s) for s in SENSORS}


def random_walk(env, steps: int = 30) -> Trajectory:
    """
    Execute a random walk through the environment.
    At each step, pick a random VALID action (one that won't crash).
    Record what was sensed and what was done.
    
    This is goal-free: the agent doesn't know about goals.
    It just wanders and we watch.
    """
    trajectory: Trajectory = []
    
    for _ in range(steps):
        sensors = read_sensors(env)
        
        # Pick from valid moves only (so we get longer trajectories)
        valid = [d for d in DIRECTIONS if sensors.get(f"free_{d}", False)]
        if not valid:
            break  # stuck
        
        action = random.choice(valid)
        try:
            env.act(action)
        except Exception:
            break
        
        trajectory.append((sensors, action))
    
    return trajectory


def biased_walk(env, steps: int = 30, momentum: float = 0.6) -> Trajectory:
    """
    A walk with momentum — tends to continue in the same direction.
    This produces more structured trajectories that reveal corridor-like
    patterns in the environment.
    """
    trajectory: Trajectory = []
    last_action = None
    
    for _ in range(steps):
        sensors = read_sensors(env)
        valid = [d for d in DIRECTIONS if sensors.get(f"free_{d}", False)]
        if not valid:
            break
        
        # Momentum: prefer continuing in the same direction
        if last_action and last_action in valid and random.random() < momentum:
            action = last_action
        else:
            action = random.choice(valid)
        
        try:
            env.act(action)
        except Exception:
            break
        
        trajectory.append((sensors, action))
        last_action = action
    
    return trajectory


def observe_environment(env_factory, n_walks: int = 20, steps: int = 30) -> List[Trajectory]:
    """
    Generate multiple trajectories through an environment.
    Half random, half with momentum (to get diverse observation patterns).
    """
    trajectories = []
    for i in range(n_walks):
        env = env_factory()
        if i % 2 == 0:
            trajectories.append(random_walk(env, steps))
        else:
            trajectories.append(biased_walk(env, steps))
    return trajectories


def trajectory_to_action_string(traj: Trajectory) -> str:
    """Convert a trajectory to a raw action sequence for display."""
    return " → ".join(action for _, action in traj)


def trajectory_to_sensor_action_pairs(traj: Trajectory) -> List[Tuple[str, str]]:
    """
    Convert trajectory to (sensor_pattern, action) pairs.
    The sensor_pattern is a compact string encoding which directions are free.
    
    Example: "RDLU" means right=free, down=free, left=blocked, up=blocked
             → action "right"
    
    These pairs are the fundamental unit of observation.
    Compression means: find the shortest program that maps these sensor
    patterns to these actions.
    """
    pairs = []
    for sensors, action in traj:
        pattern = ""
        for d in DIRECTIONS:
            pattern += d[0].upper() if sensors.get(f"free_{d}", False) else d[0].lower()
        pairs.append((pattern, action))
    return pairs

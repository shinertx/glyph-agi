#!/usr/bin/env python3
"""
GlyphCode v6.0 - Attempt-based contrastive compression.

Question:
  Can an agent invent reusable action language by compressing the difference
  between failed and successful experience, then use that language to improve
  search and transfer in a different environment?

This is not a proof of the final thesis. It is the first executable contrastive
track. It still uses hand-defined role slots to transfer between domains; that
is a crutch to remove in later experiments.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import permutations, product
import random
from typing import Dict, Iterable, List, Sequence, Tuple


Rule = Tuple[str, str]          # (sensor_slot, action_slot)
Fragment = Tuple[Rule, ...]
StateSignature = Tuple[int, ...]
TriggerPattern = Tuple[int | None, ...]
TransitionKey = Tuple[StateSignature, Rule, StateSignature, Tuple[int, int], str]
TransitionFragment = Tuple[TransitionKey, ...]


@dataclass(frozen=True)
class ContextSymbol:
    name: str
    trigger: TriggerPattern
    fragment: Fragment


Instruction = Rule | ContextSymbol
Program = Tuple[Instruction, ...]


ROLE_SENSORS = ("s0", "s1", "s2", "s3")
ROLE_ACTIONS = ("a0", "a1", "a2", "a3")
PRIMITIVE_RULES: Tuple[Rule, ...] = tuple(zip(ROLE_SENSORS, ROLE_ACTIONS))
STATE_SIGNATURE_LENGTH = 5 + len(ROLE_SENSORS)
RANDOM_ABSTRACT_SWEEP_COUNT = 8
SEQUENCE_RANDOM_SWEEP_COUNT = 40
SEQUENCE_SUITE_RANDOM_SWEEP_COUNT = 200
SEQUENCE_LONG_RANDOM_SWEEP_COUNT = 80
SEQUENCE_HARD_RANDOM_SWEEP_COUNT = 40

R0 = PRIMITIVE_RULES[0]
R1 = PRIMITIVE_RULES[1]
R2 = PRIMITIVE_RULES[2]
R3 = PRIMITIVE_RULES[3]


GRID_BINDING = {
    "s0": "open_east",
    "s1": "open_south",
    "s2": "open_north",
    "s3": "open_west",
    "a0": "east",
    "a1": "south",
    "a2": "north",
    "a3": "west",
}

DESCENT_BINDING = {
    "s0": "gap_below",
    "s1": "gap_right",
    "s2": "gap_left",
    "s3": "gap_above",
    "a0": "drop",
    "a1": "slide_right",
    "a2": "slide_left",
    "a3": "climb",
}

DESCENT_ROLE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("gap_below", "drop"),
    ("gap_right", "slide_right"),
    ("gap_left", "slide_left"),
    ("gap_above", "climb"),
)
HAND_DEFINED_DESCENT_ROLE_ORDER = (0, 1, 2, 3)


@dataclass(frozen=True)
class WorldDef:
    name: str
    layout: Tuple[Tuple[int, ...], ...]
    start: Tuple[int, int]
    domain: str


class World:
    def __init__(self, world_def: WorldDef):
        self.name = world_def.name
        self.domain = world_def.domain
        self.grid = [list(row) for row in world_def.layout]
        self.pos = list(world_def.start)
        self.start = world_def.start
        self.goal = self._find(2)
        self.crashed = False

    def _find(self, val: int) -> Tuple[int, int]:
        for r, row in enumerate(self.grid):
            for c, cell in enumerate(row):
                if cell == val:
                    return (r, c)
        raise ValueError("world has no goal")

    def _peek(self, dr: int, dc: int) -> int:
        r = self.pos[0] + dr
        c = self.pos[1] + dc
        if 0 <= r < len(self.grid) and 0 <= c < len(self.grid[0]):
            return self.grid[r][c]
        return -1

    def sense(self, sensor_name: str) -> bool:
        deltas = {
            "open_east": (0, 1),
            "open_south": (1, 0),
            "open_north": (-1, 0),
            "open_west": (0, -1),
            "gap_below": (1, 0),
            "gap_right": (0, 1),
            "gap_left": (0, -1),
            "gap_above": (-1, 0),
        }
        if sensor_name not in deltas:
            return False
        return self._peek(*deltas[sensor_name]) in (0, 2)

    def act(self, action_name: str) -> None:
        deltas = {
            "east": (0, 1),
            "south": (1, 0),
            "north": (-1, 0),
            "west": (0, -1),
            "drop": (1, 0),
            "slide_right": (0, 1),
            "slide_left": (0, -1),
            "climb": (-1, 0),
        }
        if action_name not in deltas:
            self.crashed = True
            return
        dr, dc = deltas[action_name]
        r = self.pos[0] + dr
        c = self.pos[1] + dc
        if 0 <= r < len(self.grid) and 0 <= c < len(self.grid[0]) and self.grid[r][c] != 1:
            self.pos = [r, c]
        else:
            self.crashed = True

    def solved(self) -> bool:
        return tuple(self.pos) == self.goal

    def distance(self) -> int:
        return abs(self.pos[0] - self.goal[0]) + abs(self.pos[1] - self.goal[1])


GRID_TRAIN = [
    WorldDef("G0", ((0, 1, 2), (0, 0, 0)), (0, 0), "grid"),
    WorldDef("G1", ((0, 0, 0), (1, 1, 0), (0, 0, 2)), (0, 0), "grid"),
    WorldDef("G2", ((0, 1, 0), (0, 0, 2)), (0, 0), "grid"),
    WorldDef("G3", ((0, 1, 0, 0), (0, 0, 0, 2)), (0, 0), "grid"),
    WorldDef("G4", ((0, 0, 1, 0), (0, 0, 0, 2)), (0, 0), "grid"),
]

GRID_HOLDOUT = [
    WorldDef("GH0", ((0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 2)), (0, 0), "grid"),
    WorldDef("GH1", ((0, 0, 0, 0, 0), (1, 1, 1, 1, 0), (0, 0, 0, 0, 2)), (0, 0), "grid"),
]

DESCENT_TRAIN = [
    WorldDef("D0", ((0, 0, 0), (0, 0, 0), (0, 0, 2)), (0, 0), "descent"),
    WorldDef("D1", ((0, 0, 0), (1, 1, 0), (0, 0, 2)), (0, 0), "descent"),
    WorldDef("D2", ((0, 0, 0), (0, 1, 1), (2, 0, 0)), (0, 2), "descent"),
    WorldDef("D3", ((0, 0, 0, 0), (1, 1, 1, 0), (0, 0, 0, 0), (0, 1, 1, 1), (2, 0, 0, 0)), (0, 0), "descent"),
    WorldDef("D4", ((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), (2, 0, 0)), (0, 0), "descent"),
]

DESCENT_HOLDOUT = [
    WorldDef("DH0", ((0, 0, 0, 0, 0), (1, 1, 1, 1, 0), (0, 0, 0, 0, 2)), (0, 0), "descent"),
    WorldDef("DH1", ((0, 0, 0), (0, 1, 1), (0, 0, 0), (1, 1, 0), (2, 0, 0)), (0, 2), "descent"),
    WorldDef("DH2", ((0, 0), (0, 0), (0, 2)), (0, 0), "descent"),
]


def sequence_world(name: str, path: Fragment, domain: str) -> WorldDef:
    deltas = {
        "s0": (1, 0),
        "s1": (0, 1),
        "s2": (0, -1),
        "s3": (-1, 0),
    }
    row = 0
    col = 0
    cells = [(row, col)]
    for sensor_slot, _ in path:
        dr, dc = deltas[sensor_slot]
        row += dr
        col += dc
        cells.append((row, col))

    min_row = min(r for r, _ in cells)
    min_col = min(c for _, c in cells)
    normalized = [(r - min_row, c - min_col) for r, c in cells]
    max_row = max(r for r, _ in normalized)
    max_col = max(c for _, c in normalized)
    layout = [[1 for _ in range(max_col + 1)] for _ in range(max_row + 1)]
    for r, c in normalized:
        layout[r][c] = 0
    goal = normalized[-1]
    layout[goal[0]][goal[1]] = 2
    return WorldDef(
        name,
        tuple(tuple(row_cells) for row_cells in layout),
        normalized[0],
        domain,
    )


SEQ_A: Fragment = (R1, R1, R0)
SEQ_B: Fragment = (R0, R1, R0)
SEQ_C: Fragment = (R1, R0, R1)
SEQ_STRESS: Fragment = (R1, R0, R0, R1, R0, R0, R0)
SEQ_REPEAT9: Fragment = (R1, R0, R0) * 3
SEQ_REPEAT10: Fragment = ((R1, R0, R0) * 4)[:10]
SEQ_PAIRCHAIN8: Fragment = (R1, R0, R0, R1, R0, R1, R0, R0)
SEQ_PAIRCHAIN9: Fragment = (R1, R0, R0, R1, R0, R1, R0, R0, R1)
SEQ_HARD_A: Fragment = (R0, R0, R0, R1, R1, R1, R1)
SEQ_HARD_B: Fragment = (R0, R1, R1, R1, R1, R1, R0)
SEQ_HARD_C: Fragment = (R0, R1, R0, R0, R0, R1, R1, R1)
SEQ_HARD_D: Fragment = (R0, R1, R1, R0, R0, R0, R1, R1)
SEQ_HARD_E: Fragment = (R0, R1, R1, R1, R0, R0, R0, R1)

SEQUENCE_STRESS_MOTIFS: Dict[str, Fragment] = {
    "current7": SEQ_STRESS,
    "repeat9": SEQ_REPEAT9,
    "repeat10": SEQ_REPEAT10,
    "pairchain8": SEQ_PAIRCHAIN8,
    "pairchain9": SEQ_PAIRCHAIN9,
}

SEQUENCE_POSTHOC_HARD_MOTIFS: Dict[str, Fragment] = {
    "hardA": SEQ_HARD_A,
    "hardB": SEQ_HARD_B,
    "hardC": SEQ_HARD_C,
    "hardD": SEQ_HARD_D,
    "hardE": SEQ_HARD_E,
}

BINDING_TRAIN_MOTIFS = ("current7", "repeat9", "repeat10")
BINDING_HOLDOUT_MOTIFS = ("pairchain8", "pairchain9")

SEQUENCE_SOURCE_TRAIN = [
    sequence_world("SG0", SEQ_A + SEQ_B, "grid"),
    sequence_world("SG1", SEQ_A + SEQ_C, "grid"),
    sequence_world("SG2", SEQ_B + SEQ_A, "grid"),
    sequence_world("SG3", SEQ_C + SEQ_B, "grid"),
]

SEQUENCE_TARGET_TRAIN = [
    sequence_world("SD0", SEQ_STRESS, "descent"),
    sequence_world("SD1", SEQ_STRESS, "descent"),
    sequence_world("SD2", SEQ_STRESS, "descent"),
]

SEQUENCE_TARGET_HOLDOUT = [
    sequence_world("SDH0", SEQ_STRESS, "descent"),
    sequence_world("SDH1", SEQ_STRESS, "descent"),
]


@dataclass
class Attempt:
    policy: Fragment
    solved: int
    total: int
    progress: int
    crashes: int
    steps: int
    score: float
    positive_fragments: Counter
    negative_fragments: Counter
    passive_fragments: Counter
    positive_transitions: Counter
    negative_transitions: Counter
    passive_transitions: Counter


@dataclass
class ProgramAttempt:
    program: Program
    solved: int
    total: int
    progress: int
    crashes: int
    steps: int
    score: float


@dataclass
class PolicyScore:
    policy: Fragment
    solved: int
    total: int
    progress: int
    crashes: int
    steps: int
    score: float


def bind_rule(rule: Rule, binding: Dict[str, str]) -> Tuple[str, str]:
    sensor_slot, action_slot = rule
    return binding[sensor_slot], binding[action_slot]


def binding_for(domain: str) -> Dict[str, str]:
    return GRID_BINDING if domain == "grid" else DESCENT_BINDING


def descent_binding_from_role_order(order: Tuple[int, ...]) -> Dict[str, str]:
    binding: Dict[str, str] = {}
    for role_index, pair_index in enumerate(order):
        sensor_name, action_name = DESCENT_ROLE_PAIRS[pair_index]
        binding[ROLE_SENSORS[role_index]] = sensor_name
        binding[ROLE_ACTIONS[role_index]] = action_name
    return binding


def role_order_text(order: Tuple[int, ...]) -> str:
    return "".join(str(index) for index in order)


def sensor_context(world: World, binding: Dict[str, str]) -> Tuple[int, ...]:
    return tuple(int(world.sense(binding[sensor_slot])) for sensor_slot in ROLE_SENSORS)


def clipped(value: int, cap: int = 2) -> int:
    return min(abs(value), cap)


def sign(value: int) -> int:
    if value < 0:
        return -1
    if value > 0:
        return 1
    return 0


def state_signature(world: World, binding: Dict[str, str]) -> StateSignature:
    row_delta = world.goal[0] - world.pos[0]
    col_delta = world.goal[1] - world.pos[1]
    base = (
        sign(row_delta),
        sign(col_delta),
        clipped(row_delta),
        clipped(col_delta),
        min(world.distance(), 4),
    )
    return base + sensor_context(world, binding)


def exact_trigger(signature: StateSignature) -> TriggerPattern:
    return tuple(signature)


def generalized_trigger(signatures: Sequence[StateSignature]) -> TriggerPattern:
    if not signatures:
        return tuple()
    pattern = []
    for values in zip(*signatures):
        first = values[0]
        pattern.append(first if all(value == first for value in values) else None)
    return tuple(pattern)


def trigger_matches(pattern: TriggerPattern, signature: StateSignature) -> bool:
    return len(pattern) == len(signature) and all(
        expected is None or expected == actual
        for expected, actual in zip(pattern, signature)
    )


def transition_outcome(before_distance: int, after_distance: int, crashed: bool, solved: bool) -> str:
    if solved:
        return "solve"
    if crashed:
        return "crash"
    if after_distance < before_distance:
        return "improve"
    if after_distance > before_distance:
        return "worse"
    return "stall"


def execute_policy(policy: Fragment, world_def: WorldDef, max_steps: int = 30) -> Dict:
    world = World(world_def)
    binding = binding_for(world_def.domain)
    start_distance = world.distance()
    best_distance = start_distance
    steps = 0
    fired_rules: List[Rule] = []
    step_records = []

    if not policy:
        return {
            "solved": 0,
            "progress": 0,
            "crashed": 0,
            "steps": 0,
            "fired_rules": [],
            "step_records": [],
            "final_distance": start_distance,
        }

    for _ in range(max_steps):
        acted = False
        for rule in policy:
            sensor, action = bind_rule(rule, binding)
            if world.sense(sensor):
                before_pos = tuple(world.pos)
                before_state = state_signature(world, binding)
                before_distance = world.distance()
                world.act(action)
                after_pos = tuple(world.pos)
                after_state = state_signature(world, binding)
                after_distance = world.distance()
                outcome = transition_outcome(
                    before_distance, after_distance, world.crashed, world.solved()
                )
                acted = True
                steps += 1
                fired_rules.append(rule)
                step_records.append({
                    "before_state": before_state,
                    "rule": rule,
                    "after_state": after_state,
                    "movement": (after_pos[0] - before_pos[0], after_pos[1] - before_pos[1]),
                    "outcome": outcome,
                    "improved": after_distance < before_distance,
                    "crashed": world.crashed,
                    "solved": world.solved(),
                })
                break
        if not acted:
            before_pos = tuple(world.pos)
            before_state = state_signature(world, binding)
            before_distance = world.distance()
            sensor, action = bind_rule(policy[0], binding)
            world.act(action)
            after_pos = tuple(world.pos)
            after_state = state_signature(world, binding)
            after_distance = world.distance()
            outcome = transition_outcome(
                before_distance, after_distance, world.crashed, world.solved()
            )
            steps += 1
            fired_rules.append(policy[0])
            step_records.append({
                "before_state": before_state,
                "rule": policy[0],
                "after_state": after_state,
                "movement": (after_pos[0] - before_pos[0], after_pos[1] - before_pos[1]),
                "outcome": outcome,
                "improved": after_distance < before_distance,
                "crashed": world.crashed,
                "solved": world.solved(),
            })
        best_distance = min(best_distance, world.distance())
        if world.solved():
            break
        if world.crashed:
            break

    return {
        "solved": int(world.solved()),
        "progress": max(0, start_distance - best_distance),
        "crashed": int(world.crashed and not world.solved()),
        "steps": steps,
        "fired_rules": fired_rules,
        "step_records": step_records,
        "final_distance": world.distance(),
    }


def evaluate_policy_fast(policy: Fragment, worlds: Sequence[WorldDef], max_steps: int = 30) -> PolicyScore:
    solved = 0
    progress = 0
    crashes = 0
    steps = 0
    for world_def in worlds:
        world = World(world_def)
        binding = binding_for(world_def.domain)
        bound_policy = tuple(bind_rule(rule, binding) for rule in policy)
        start_distance = world.distance()
        best_distance = start_distance

        if not bound_policy:
            continue

        for _ in range(max_steps):
            acted = False
            for sensor, action in bound_policy:
                if world.sense(sensor):
                    world.act(action)
                    acted = True
                    steps += 1
                    break
            if not acted:
                _, action = bound_policy[0]
                world.act(action)
                steps += 1
            best_distance = min(best_distance, world.distance())
            if world.solved() or world.crashed:
                break

        solved += int(world.solved())
        progress += max(0, start_distance - best_distance)
        crashes += int(world.crashed and not world.solved())

    score = solved * 1000.0 + progress * 20.0 - crashes * 50.0 - steps
    return PolicyScore(policy, solved, len(worlds), progress, crashes, steps, score)


def first_rule(program: Program) -> Rule:
    first = program[0]
    if isinstance(first, ContextSymbol):
        return first.fragment[0]
    return first


def fire_rule(world: World, binding: Dict[str, str], rule: Rule) -> Dict:
    before_pos = tuple(world.pos)
    before_state = state_signature(world, binding)
    before_distance = world.distance()
    _, action = bind_rule(rule, binding)
    world.act(action)
    after_pos = tuple(world.pos)
    after_state = state_signature(world, binding)
    after_distance = world.distance()
    return {
        "before_state": before_state,
        "rule": rule,
        "after_state": after_state,
        "movement": (after_pos[0] - before_pos[0], after_pos[1] - before_pos[1]),
        "outcome": transition_outcome(before_distance, after_distance, world.crashed, world.solved()),
        "improved": after_distance < before_distance,
        "crashed": world.crashed,
        "solved": world.solved(),
    }


def execute_sequence_policy(
    policy: Fragment,
    world_def: WorldDef,
    max_steps: int = 30,
    binding_override: Dict[str, str] | None = None,
) -> Dict:
    world = World(world_def)
    binding = binding_override or binding_for(world_def.domain)
    start_distance = world.distance()
    best_distance = start_distance
    steps = 0
    fired_rules: List[Rule] = []
    step_records = []

    if not policy:
        return {
            "solved": 0,
            "progress": 0,
            "crashed": 0,
            "steps": 0,
            "fired_rules": [],
            "step_records": [],
            "final_distance": start_distance,
        }

    for rule in policy[:max_steps]:
        record = fire_rule(world, binding, rule)
        record["symbol"] = None
        step_records.append(record)
        fired_rules.append(rule)
        steps += 1
        best_distance = min(best_distance, world.distance())
        if world.solved() or world.crashed:
            break

    return {
        "solved": int(world.solved()),
        "progress": max(0, start_distance - best_distance),
        "crashed": int(world.crashed and not world.solved()),
        "steps": steps,
        "fired_rules": fired_rules,
        "step_records": step_records,
        "final_distance": world.distance(),
    }


def execute_program(program: Program, world_def: WorldDef, max_steps: int = 30) -> Dict:
    world = World(world_def)
    binding = binding_for(world_def.domain)
    start_distance = world.distance()
    best_distance = start_distance
    steps = 0
    step_records = []

    if not program:
        return {
            "solved": 0,
            "progress": 0,
            "crashed": 0,
            "steps": 0,
            "step_records": [],
            "final_distance": start_distance,
        }

    for _ in range(max_steps):
        acted = False
        current_state = state_signature(world, binding)
        for instruction in program:
            if isinstance(instruction, ContextSymbol):
                if not trigger_matches(instruction.trigger, current_state):
                    continue
                fired_inside_symbol = False
                for rule in instruction.fragment:
                    sensor, _ = bind_rule(rule, binding)
                    if not world.sense(sensor):
                        continue
                    record = fire_rule(world, binding, rule)
                    record["symbol"] = instruction.name
                    step_records.append(record)
                    steps += 1
                    fired_inside_symbol = True
                    acted = True
                    best_distance = min(best_distance, world.distance())
                    if world.solved() or world.crashed:
                        break
                if fired_inside_symbol:
                    break
            else:
                sensor, _ = bind_rule(instruction, binding)
                if world.sense(sensor):
                    record = fire_rule(world, binding, instruction)
                    record["symbol"] = None
                    step_records.append(record)
                    steps += 1
                    acted = True
                    break

        if not acted:
            record = fire_rule(world, binding, first_rule(program))
            record["symbol"] = None
            step_records.append(record)
            steps += 1

        best_distance = min(best_distance, world.distance())
        if world.solved() or world.crashed:
            break

    return {
        "solved": int(world.solved()),
        "progress": max(0, start_distance - best_distance),
        "crashed": int(world.crashed and not world.solved()),
        "steps": steps,
        "step_records": step_records,
        "final_distance": world.distance(),
    }


def ending_fragments(trace: Sequence[Rule], end_index: int, max_len: int = 3) -> Iterable[Fragment]:
    for n in range(2, max_len + 1):
        start = end_index - n + 1
        if start >= 0:
            yield tuple(trace[start:end_index + 1])


def transition_fragments(records: Sequence[Dict], end_index: int, max_len: int = 3) -> Iterable[TransitionFragment]:
    for n in range(2, max_len + 1):
        start = end_index - n + 1
        if start >= 0:
            yield tuple(
                (
                    record["before_state"],
                    record["rule"],
                    record["after_state"],
                    record["movement"],
                    record["outcome"],
                )
                for record in records[start:end_index + 1]
            )


def rules_from_transition_fragment(fragment: TransitionFragment) -> Fragment:
    return tuple(rule for _, rule, _, _, _ in fragment)


def evaluate(policy: Fragment, worlds: Sequence[WorldDef]) -> Attempt:
    solved = 0
    progress = 0
    crashes = 0
    steps = 0
    positive_fragments: Counter = Counter()
    negative_fragments: Counter = Counter()
    passive_fragments: Counter = Counter()
    positive_transitions: Counter = Counter()
    negative_transitions: Counter = Counter()
    passive_transitions: Counter = Counter()
    for world_def in worlds:
        result = execute_policy(policy, world_def)
        solved += result["solved"]
        progress += result["progress"]
        crashes += result["crashed"]
        steps += result["steps"]
        trace = tuple(result["fired_rules"])
        trace_fragments = [frag for frag in fragments(trace) if len(frag) >= 2]
        passive_fragments.update(trace_fragments)
        records = result["step_records"]
        for i in range(len(records)):
            passive_transitions.update(transition_fragments(records, i))
        for i, record in enumerate(result["step_records"]):
            if record["improved"] or record["solved"]:
                weight = 3 if record["solved"] else 1
                for frag in ending_fragments(trace, i):
                    positive_fragments[frag] += weight
                for tfrag in transition_fragments(records, i):
                    positive_transitions[tfrag] += weight
            if record["crashed"] or (not record["improved"] and not record["solved"]):
                weight = 2 if record["crashed"] else 1
                for frag in ending_fragments(trace, i):
                    negative_fragments[frag] += weight
                for tfrag in transition_fragments(records, i):
                    negative_transitions[tfrag] += weight
    score = solved * 1000.0 + progress * 20.0 - crashes * 50.0 - steps
    return Attempt(
        policy,
        solved,
        len(worlds),
        progress,
        crashes,
        steps,
        score,
        positive_fragments,
        negative_fragments,
        passive_fragments,
        positive_transitions,
        negative_transitions,
        passive_transitions,
    )


def evaluate_sequence(
    policy: Fragment,
    worlds: Sequence[WorldDef],
    binding_override: Dict[str, str] | None = None,
) -> Attempt:
    solved = 0
    progress = 0
    crashes = 0
    steps = 0
    positive_fragments: Counter = Counter()
    negative_fragments: Counter = Counter()
    passive_fragments: Counter = Counter()
    positive_transitions: Counter = Counter()
    negative_transitions: Counter = Counter()
    passive_transitions: Counter = Counter()
    for world_def in worlds:
        result = execute_sequence_policy(policy, world_def, binding_override=binding_override)
        solved += result["solved"]
        progress += result["progress"]
        crashes += result["crashed"]
        steps += result["steps"]
        trace = tuple(result["fired_rules"])
        trace_fragments = [frag for frag in fragments(trace) if len(frag) >= 2]
        passive_fragments.update(trace_fragments)
        records = result["step_records"]
        for i in range(len(records)):
            passive_transitions.update(transition_fragments(records, i))
        for i, record in enumerate(records):
            if record["improved"] or record["solved"]:
                weight = 3 if record["solved"] else 1
                for frag in ending_fragments(trace, i):
                    positive_fragments[frag] += weight
                for tfrag in transition_fragments(records, i):
                    positive_transitions[tfrag] += weight
            if record["crashed"] or (not record["improved"] and not record["solved"]):
                weight = 2 if record["crashed"] else 1
                for frag in ending_fragments(trace, i):
                    negative_fragments[frag] += weight
                for tfrag in transition_fragments(records, i):
                    negative_transitions[tfrag] += weight
    score = solved * 1000.0 + progress * 20.0 - crashes * 50.0 - steps
    return Attempt(
        policy,
        solved,
        len(worlds),
        progress,
        crashes,
        steps,
        score,
        positive_fragments,
        negative_fragments,
        passive_fragments,
        positive_transitions,
        negative_transitions,
        passive_transitions,
    )


def evaluate_program(program: Program, worlds: Sequence[WorldDef]) -> ProgramAttempt:
    solved = 0
    progress = 0
    crashes = 0
    steps = 0
    for world_def in worlds:
        result = execute_program(program, world_def)
        solved += result["solved"]
        progress += result["progress"]
        crashes += result["crashed"]
        steps += result["steps"]
    score = solved * 1000.0 + progress * 20.0 - crashes * 50.0 - steps
    return ProgramAttempt(program, solved, len(worlds), progress, crashes, steps, score)


def evaluate_flat_program(program: Program, worlds: Sequence[WorldDef]) -> ProgramAttempt:
    policy = flatten_program(program)
    solved = 0
    progress = 0
    crashes = 0
    steps = 0
    for world_def in worlds:
        result = execute_policy(policy, world_def)
        solved += result["solved"]
        progress += result["progress"]
        crashes += result["crashed"]
        steps += result["steps"]
    score = solved * 1000.0 + progress * 20.0 - crashes * 50.0 - steps
    return ProgramAttempt(program, solved, len(worlds), progress, crashes, steps, score)


def policy_tokens(policy: Fragment, symbols: Sequence[Fragment] = ()) -> int:
    remaining = list(policy)
    tokens = 0
    ordered = sorted(symbols, key=len, reverse=True)
    while remaining:
        matched = False
        for symbol in ordered:
            n = len(symbol)
            if n and tuple(remaining[:n]) == symbol:
                tokens += 1
                remaining = remaining[n:]
                matched = True
                break
        if not matched:
            tokens += 1
            remaining = remaining[1:]
    return tokens


def policy_text(policy: Fragment) -> str:
    return " ".join(f"?{s}->${a}" for s, a in policy) or "<empty>"


def canonical_policy(policy: Fragment) -> Fragment:
    seen = set()
    canonical = []
    for rule in policy:
        if rule in seen:
            continue
        seen.add(rule)
        canonical.append(rule)
    return tuple(canonical)


def instruction_expanded_tokens(instruction: Instruction) -> int:
    if isinstance(instruction, ContextSymbol):
        return len(instruction.fragment)
    return 1


def program_expanded_tokens(program: Program) -> int:
    return sum(instruction_expanded_tokens(instruction) for instruction in program)


def program_symbol_tokens(program: Program) -> int:
    return len(program)


def instruction_text(instruction: Instruction) -> str:
    if isinstance(instruction, ContextSymbol):
        return f"&{instruction.name}[{policy_text(instruction.fragment)}]"
    return policy_text((instruction,))


def trigger_text(trigger: TriggerPattern) -> str:
    return "(" + ",".join("*" if value is None else str(value) for value in trigger) + ")"


def program_text(program: Program) -> str:
    return " ".join(instruction_text(instruction) for instruction in program) or "<empty>"


def flatten_program(program: Program) -> Fragment:
    rules: List[Rule] = []
    for instruction in program:
        if isinstance(instruction, ContextSymbol):
            rules.extend(instruction.fragment)
        else:
            rules.append(instruction)
    return tuple(rules)


def fragments(policy: Fragment, max_len: int = 3) -> Iterable[Fragment]:
    for n in range(1, max_len + 1):
        for i in range(0, max(0, len(policy) - n + 1)):
            yield policy[i:i + n]


def random_policy(rng: random.Random, max_len: int = 6) -> Fragment:
    length = rng.randint(1, max_len)
    return tuple(rng.choice(PRIMITIVE_RULES) for _ in range(length))


def collect_attempts(worlds: Sequence[WorldDef], count: int, seed: int = 42) -> List[Attempt]:
    rng = random.Random(seed)
    attempts = []
    seen = set()
    while len(attempts) < count:
        policy = random_policy(rng)
        if policy in seen:
            continue
        seen.add(policy)
        attempts.append(evaluate(policy, worlds))
    return attempts


def mine_contrastive_symbols(attempts: Sequence[Attempt], max_symbols: int = 6) -> List[Fragment]:
    ranked_attempts = sorted(attempts, key=lambda a: a.score, reverse=True)
    positives = ranked_attempts[: max(20, len(ranked_attempts) // 5)]
    negatives = ranked_attempts[-max(20, len(ranked_attempts) // 5):]

    pos_counts: Counter = Counter()
    neg_counts: Counter = Counter()
    for attempt in positives:
        pos_counts.update(attempt.positive_transitions)
    for attempt in negatives:
        neg_counts.update(attempt.negative_transitions)

    scores = []
    for tfrag, pos_count in pos_counts.items():
        neg_count = neg_counts.get(tfrag, 0)
        support = pos_count / max(1, sum(pos_counts.values()))
        noise = neg_count / max(1, sum(neg_counts.values()))
        lift = support - noise
        if pos_count >= 3 and lift > 0:
            rule_fragment = rules_from_transition_fragment(tfrag)
            scores.append((lift, support, pos_count, len(rule_fragment), rule_fragment))

    scores.sort(reverse=True)
    symbols = []
    seen = set()
    for _, _, _, _, frag in scores:
        if frag not in seen:
            seen.add(frag)
            symbols.append(frag)
        if len(symbols) >= max_symbols:
            break
    return symbols


def mine_trace_contrastive_symbols(attempts: Sequence[Attempt], max_symbols: int = 6) -> List[Fragment]:
    ranked_attempts = sorted(attempts, key=lambda a: a.score, reverse=True)
    positives = ranked_attempts[: max(20, len(ranked_attempts) // 5)]
    negatives = ranked_attempts[-max(20, len(ranked_attempts) // 5):]

    pos_counts: Counter = Counter()
    neg_counts: Counter = Counter()
    for attempt in positives:
        pos_counts.update(attempt.positive_fragments)
    for attempt in negatives:
        neg_counts.update(attempt.negative_fragments)

    scores = []
    total_positive = sum(pos_counts.values()) or 1
    total_negative = sum(neg_counts.values()) or 1
    for frag, pos_count in pos_counts.items():
        if len(frag) < 2:
            continue
        support = pos_count / total_positive
        noise = neg_counts.get(frag, 0) / total_negative
        lift = support - noise
        if lift > 0:
            scores.append((lift, support, pos_count, len(frag), frag))

    scores.sort(reverse=True)
    symbols = []
    seen = set()
    for _, _, _, _, frag in scores:
        if frag not in seen:
            seen.add(frag)
            symbols.append(frag)
        if len(symbols) >= max_symbols:
            break
    return symbols


def mine_trace_compression_symbols(attempts: Sequence[Attempt], max_symbols: int = 6) -> List[Fragment]:
    ranked_attempts = sorted(attempts, key=lambda a: a.score, reverse=True)
    positives = ranked_attempts[: max(20, len(ranked_attempts) // 5)]
    negatives = ranked_attempts[-max(20, len(ranked_attempts) // 5):]

    pos_counts: Counter = Counter()
    neg_counts: Counter = Counter()
    for attempt in positives:
        pos_counts.update(attempt.passive_fragments)
    for attempt in negatives:
        neg_counts.update(attempt.passive_fragments)

    scores = []
    for frag, pos_count in pos_counts.items():
        if len(frag) < 2:
            continue
        compression_value = len(frag) - 1
        score = (pos_count - neg_counts.get(frag, 0)) * compression_value
        if score > 0:
            scores.append((score, pos_count, len(frag), frag))

    scores.sort(reverse=True)
    symbols = []
    seen = set()
    for _, _, _, frag in scores:
        if frag not in seen:
            seen.add(frag)
            symbols.append(frag)
        if len(symbols) >= max_symbols:
            break
    return symbols


def mine_passive_symbols(attempts: Sequence[Attempt], max_symbols: int = 6) -> List[Fragment]:
    counts: Counter = Counter()
    for attempt in attempts:
        counts.update({rules_from_transition_fragment(tfrag): count for tfrag, count in attempt.passive_transitions.items()})
    return [frag for frag, _ in counts.most_common(max_symbols)]


def mine_random_symbols(count: int, seed: int = 7, max_len: int = 3) -> List[Fragment]:
    rng = random.Random(seed)
    symbols = []
    seen = set()
    while len(symbols) < count:
        frag = random_policy(rng, max_len=max_len)
        if len(frag) < 2 or frag in seen:
            continue
        seen.add(frag)
        symbols.append(frag)
    return symbols


def mine_sequence_long_trace_contrastive_symbols(
    attempts: Sequence[Attempt],
    max_symbols: int = 6,
    max_len: int = 6,
) -> List[Fragment]:
    ranked_attempts = sorted(attempts, key=lambda a: a.score, reverse=True)
    positives = ranked_attempts[: max(20, len(ranked_attempts) // 5)]
    negatives = ranked_attempts[-max(20, len(ranked_attempts) // 5):]

    pos_counts: Counter = Counter()
    neg_counts: Counter = Counter()
    for attempt in positives:
        for world_def in SEQUENCE_SOURCE_TRAIN:
            result = execute_sequence_policy(attempt.policy, world_def)
            trace = tuple(result["fired_rules"])
            for i, record in enumerate(result["step_records"]):
                if record["improved"] or record["solved"]:
                    weight = 3 if record["solved"] else 1
                    for frag in ending_fragments(trace, i, max_len=max_len):
                        pos_counts[frag] += weight
    for attempt in negatives:
        for world_def in SEQUENCE_SOURCE_TRAIN:
            result = execute_sequence_policy(attempt.policy, world_def)
            trace = tuple(result["fired_rules"])
            for i, record in enumerate(result["step_records"]):
                if record["crashed"] or (not record["improved"] and not record["solved"]):
                    weight = 2 if record["crashed"] else 1
                    for frag in ending_fragments(trace, i, max_len=max_len):
                        neg_counts[frag] += weight

    total_positive = sum(pos_counts.values()) or 1
    total_negative = sum(neg_counts.values()) or 1
    scores = []
    for frag, pos_count in pos_counts.items():
        neg_count = neg_counts.get(frag, 0)
        lift = (pos_count / total_positive) - (neg_count / total_negative)
        compression_value = len(frag) - 1
        if pos_count >= 3 and lift > 0:
            scores.append((lift * compression_value, lift, pos_count, len(frag), frag))

    scores.sort(reverse=True)
    symbols = []
    seen = set()
    for _, _, _, _, frag in scores:
        if frag not in seen:
            seen.add(frag)
            symbols.append(frag)
        if len(symbols) >= max_symbols:
            break
    return symbols


def make_context_symbol(name: str, transition_fragment: TransitionFragment) -> ContextSymbol:
    trigger = exact_trigger(transition_fragment[0][0])
    return ContextSymbol(name=name, trigger=trigger, fragment=rules_from_transition_fragment(transition_fragment))


def make_abstract_symbol(name: str, fragment: Fragment, triggers: Sequence[StateSignature]) -> ContextSymbol:
    return ContextSymbol(name=name, trigger=generalized_trigger(triggers), fragment=fragment)


def mine_contrastive_context_symbols(attempts: Sequence[Attempt], max_symbols: int = 6) -> List[ContextSymbol]:
    ranked_attempts = sorted(attempts, key=lambda a: a.score, reverse=True)
    positives = ranked_attempts[: max(20, len(ranked_attempts) // 5)]
    negatives = ranked_attempts[-max(20, len(ranked_attempts) // 5):]

    pos_counts: Counter = Counter()
    neg_counts: Counter = Counter()
    for attempt in positives:
        pos_counts.update(attempt.positive_transitions)
    for attempt in negatives:
        neg_counts.update(attempt.negative_transitions)

    scores = []
    for tfrag, pos_count in pos_counts.items():
        neg_count = neg_counts.get(tfrag, 0)
        support = pos_count / max(1, sum(pos_counts.values()))
        noise = neg_count / max(1, sum(neg_counts.values()))
        lift = support - noise
        if pos_count >= 3 and lift > 0:
            scores.append((lift, support, pos_count, len(tfrag), tfrag))

    scores.sort(reverse=True)
    symbols = []
    seen = set()
    for _, _, _, _, tfrag in scores:
        key = (tfrag[0][0], rules_from_transition_fragment(tfrag))
        if key in seen:
            continue
        seen.add(key)
        symbols.append(make_context_symbol(f"cx{len(symbols)}", tfrag))
        if len(symbols) >= max_symbols:
            break
    return symbols


def mine_passive_context_symbols(attempts: Sequence[Attempt], max_symbols: int = 6) -> List[ContextSymbol]:
    counts: Counter = Counter()
    for attempt in attempts:
        counts.update(attempt.passive_transitions)
    symbols = []
    seen = set()
    for tfrag, _ in counts.most_common():
        key = (tfrag[0][0], rules_from_transition_fragment(tfrag))
        if key in seen:
            continue
        seen.add(key)
        symbols.append(make_context_symbol(f"px{len(symbols)}", tfrag))
        if len(symbols) >= max_symbols:
            break
    return symbols


def mine_random_context_symbols(attempts: Sequence[Attempt], count: int, seed: int = 11) -> List[ContextSymbol]:
    rng = random.Random(seed)
    trigger_pool = sorted({
        tfrag[0][0]
        for attempt in attempts
        for tfrag in attempt.passive_transitions
    })
    if not trigger_pool:
        trigger_pool = [(0,) * 9]
    symbols = []
    seen = set()
    while len(symbols) < count:
        trigger = rng.choice(trigger_pool)
        fragment = random_policy(rng, max_len=3)
        if len(fragment) < 2:
            continue
        key = (trigger, fragment)
        if key in seen:
            continue
        seen.add(key)
        symbols.append(ContextSymbol(f"rx{len(symbols)}", exact_trigger(trigger), fragment))
    return symbols


def mine_contrastive_abstract_symbols(attempts: Sequence[Attempt], max_symbols: int = 6) -> List[ContextSymbol]:
    ranked_attempts = sorted(attempts, key=lambda a: a.score, reverse=True)
    positives = ranked_attempts[: max(20, len(ranked_attempts) // 5)]
    negatives = ranked_attempts[-max(20, len(ranked_attempts) // 5):]

    pos_counts: Counter = Counter()
    neg_counts: Counter = Counter()
    triggers_by_fragment: Dict[Fragment, List[StateSignature]] = {}
    for attempt in positives:
        for tfrag, count in attempt.positive_transitions.items():
            fragment = rules_from_transition_fragment(tfrag)
            pos_counts[fragment] += count
            triggers_by_fragment.setdefault(fragment, []).append(tfrag[0][0])
    for attempt in negatives:
        for tfrag, count in attempt.negative_transitions.items():
            neg_counts[rules_from_transition_fragment(tfrag)] += count

    scores = []
    for fragment, pos_count in pos_counts.items():
        neg_count = neg_counts.get(fragment, 0)
        support = pos_count / max(1, sum(pos_counts.values()))
        noise = neg_count / max(1, sum(neg_counts.values()))
        lift = support - noise
        if pos_count >= 3 and lift > 0:
            pattern = generalized_trigger(triggers_by_fragment[fragment])
            specificity = sum(value is not None for value in pattern)
            scores.append((lift, support, pos_count, -specificity, len(fragment), fragment))

    scores.sort(reverse=True)
    symbols = []
    seen = set()
    for _, _, _, _, _, fragment in scores:
        pattern = generalized_trigger(triggers_by_fragment[fragment])
        key = (pattern, fragment)
        if key in seen:
            continue
        seen.add(key)
        symbols.append(make_abstract_symbol(f"ca{len(symbols)}", fragment, triggers_by_fragment[fragment]))
        if len(symbols) >= max_symbols:
            break
    return symbols


def mine_passive_abstract_symbols(attempts: Sequence[Attempt], max_symbols: int = 6) -> List[ContextSymbol]:
    counts: Counter = Counter()
    triggers_by_fragment: Dict[Fragment, List[StateSignature]] = {}
    for attempt in attempts:
        for tfrag, count in attempt.passive_transitions.items():
            fragment = rules_from_transition_fragment(tfrag)
            counts[fragment] += count
            triggers_by_fragment.setdefault(fragment, []).append(tfrag[0][0])

    symbols = []
    seen = set()
    for fragment, _ in counts.most_common():
        pattern = generalized_trigger(triggers_by_fragment[fragment])
        key = (pattern, fragment)
        if key in seen:
            continue
        seen.add(key)
        symbols.append(make_abstract_symbol(f"pa{len(symbols)}", fragment, triggers_by_fragment[fragment]))
        if len(symbols) >= max_symbols:
            break
    return symbols


def mine_random_abstract_symbols(attempts: Sequence[Attempt], count: int, seed: int = 17) -> List[ContextSymbol]:
    rng = random.Random(seed)
    trigger_pool = sorted({
        tfrag[0][0]
        for attempt in attempts
        for tfrag in attempt.passive_transitions
    })
    if not trigger_pool:
        trigger_pool = [(0,) * 9]
    symbols = []
    seen = set()
    while len(symbols) < count:
        triggers = rng.sample(trigger_pool, k=min(len(trigger_pool), rng.randint(2, 5)))
        fragment = random_policy(rng, max_len=3)
        if len(fragment) < 2:
            continue
        pattern = generalized_trigger(triggers)
        key = (pattern, fragment)
        if key in seen:
            continue
        seen.add(key)
        symbols.append(ContextSymbol(f"ra{len(symbols)}", pattern, fragment))
    return symbols


def random_source_free_trigger(rng: random.Random) -> TriggerPattern:
    domains = [
        (-1, 0, 1),
        (-1, 0, 1),
        (0, 1, 2),
        (0, 1, 2),
        (0, 1, 2, 3, 4),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
    ]
    pattern = []
    for domain in domains:
        pattern.append(None if rng.random() < 0.55 else rng.choice(domain))
    return tuple(pattern)


def mine_source_free_random_symbols(count: int, seed: int = 23) -> List[ContextSymbol]:
    rng = random.Random(seed)
    symbols = []
    seen = set()
    while len(symbols) < count:
        trigger = random_source_free_trigger(rng)
        fragment = random_policy(rng, max_len=3)
        if len(fragment) < 2:
            continue
        key = (trigger, fragment)
        if key in seen:
            continue
        seen.add(key)
        symbols.append(ContextSymbol(f"sf{len(symbols)}", trigger, fragment))
    return symbols


def mine_always_on_random_symbols(count: int, seed: int = 29) -> List[ContextSymbol]:
    rng = random.Random(seed)
    symbols = []
    seen = set()
    trigger = tuple(None for _ in range(STATE_SIGNATURE_LENGTH))
    while len(symbols) < count:
        fragment = random_policy(rng, max_len=3)
        if len(fragment) < 2 or fragment in seen:
            continue
        seen.add(fragment)
        symbols.append(ContextSymbol(f"ao{len(symbols)}", trigger, fragment))
    return symbols


def force_always_on_symbols(symbols: Sequence[ContextSymbol], prefix: str) -> List[ContextSymbol]:
    trigger = tuple(None for _ in range(STATE_SIGNATURE_LENGTH))
    return [
        ContextSymbol(f"{prefix}{i}", trigger, symbol.fragment)
        for i, symbol in enumerate(symbols)
    ]


def search(
    worlds: Sequence[WorldDef],
    symbols: Sequence[Fragment],
    beam_width: int = 24,
    depth: int = 5,
    compression_bonus_weight: float = 12.0,
) -> Tuple[Attempt, Dict[str, int]]:
    beam: List[Fragment] = [tuple()]
    best = evaluate(tuple(), worlds)
    candidates_scored = 1
    building_blocks = list(PRIMITIVE_RULES) + list(symbols)

    for _ in range(depth):
        candidates = set()
        for policy in beam:
            for block in building_blocks:
                candidate = policy + (block if isinstance(block[0], tuple) else (block,))
                if len(candidate) <= 10:
                    candidates.add(candidate)

        scored = []
        for candidate in sorted(candidates, key=policy_text):
            attempt = evaluate(candidate, worlds)
            compression_bonus = compression_bonus_weight / max(policy_tokens(candidate, symbols), 1)
            attempt.score += compression_bonus
            scored.append(attempt)
            candidates_scored += 1

        scored.sort(key=lambda a: (-a.score, policy_tokens(a.policy, symbols), policy_text(a.policy)))
        if scored and scored[0].score > best.score:
            best = scored[0]
        beam = [attempt.policy for attempt in scored[:beam_width]]

    return best, {"candidates_scored": candidates_scored, "depth": depth}


def search_sequence(
    worlds: Sequence[WorldDef],
    symbols: Sequence[Fragment],
    beam_width: int = 32,
    depth: int = 5,
    max_expanded_tokens: int = 12,
    compression_bonus_weight: float = 12.0,
    binding_override: Dict[str, str] | None = None,
) -> Tuple[Attempt, Dict[str, int]]:
    beam: List[Fragment] = [tuple()]
    best = evaluate_sequence(tuple(), worlds, binding_override=binding_override)
    candidates_scored = 1
    building_blocks = list(PRIMITIVE_RULES) + list(symbols)

    for _ in range(depth):
        candidates = set()
        for policy in beam:
            for block in building_blocks:
                candidate = policy + (block if isinstance(block[0], tuple) else (block,))
                if len(candidate) <= max_expanded_tokens:
                    candidates.add(candidate)

        scored = []
        for candidate in sorted(candidates, key=policy_text):
            attempt = evaluate_sequence(candidate, worlds, binding_override=binding_override)
            compression_bonus = compression_bonus_weight / max(policy_tokens(candidate, symbols), 1)
            attempt.score += compression_bonus
            scored.append(attempt)
            candidates_scored += 1

        scored.sort(key=lambda a: (-a.score, policy_tokens(a.policy, symbols), policy_text(a.policy)))
        if scored and scored[0].score > best.score:
            best = scored[0]
        beam = [attempt.policy for attempt in scored[:beam_width]]

    return best, {
        "candidates_scored": candidates_scored,
        "depth": depth,
        "max_expanded_tokens": max_expanded_tokens,
    }


def search_program(
    worlds: Sequence[WorldDef],
    symbols: Sequence[ContextSymbol],
    beam_width: int = 24,
    depth: int = 5,
    compression_bonus_weight: float = 12.0,
) -> Tuple[ProgramAttempt, Dict[str, int]]:
    beam: List[Program] = [tuple()]
    best = evaluate_program(tuple(), worlds)
    candidates_scored = 1
    building_blocks: List[Instruction] = list(PRIMITIVE_RULES) + list(symbols)

    for _ in range(depth):
        candidates = set()
        for program in beam:
            for block in building_blocks:
                candidate = program + (block,)
                if program_expanded_tokens(candidate) <= 10:
                    candidates.add(candidate)

        scored = []
        for candidate in sorted(candidates, key=program_text):
            attempt = evaluate_program(candidate, worlds)
            compression_bonus = compression_bonus_weight / max(program_symbol_tokens(candidate), 1)
            attempt.score += compression_bonus
            scored.append(attempt)
            candidates_scored += 1

        scored.sort(key=lambda a: (-a.score, program_symbol_tokens(a.program), program_text(a.program)))
        if scored and scored[0].score > best.score:
            best = scored[0]
        beam = [attempt.program for attempt in scored[:beam_width]]

    return best, {"candidates_scored": candidates_scored, "depth": depth}


def search_flat_program(
    worlds: Sequence[WorldDef],
    symbols: Sequence[ContextSymbol],
    beam_width: int = 24,
    depth: int = 5,
    compression_bonus_weight: float = 12.0,
) -> Tuple[ProgramAttempt, Dict[str, int]]:
    beam: List[Program] = [tuple()]
    best = evaluate_flat_program(tuple(), worlds)
    candidates_scored = 1
    building_blocks: List[Instruction] = list(PRIMITIVE_RULES) + list(symbols)

    for _ in range(depth):
        candidates = set()
        for program in beam:
            for block in building_blocks:
                candidate = program + (block,)
                if program_expanded_tokens(candidate) <= 10:
                    candidates.add(candidate)

        scored = []
        for candidate in sorted(candidates, key=program_text):
            attempt = evaluate_flat_program(candidate, worlds)
            compression_bonus = compression_bonus_weight / max(program_symbol_tokens(candidate), 1)
            attempt.score += compression_bonus
            scored.append(attempt)
            candidates_scored += 1

        scored.sort(key=lambda a: (-a.score, program_symbol_tokens(a.program), program_text(a.program)))
        if scored and scored[0].score > best.score:
            best = scored[0]
        beam = [attempt.program for attempt in scored[:beam_width]]

    return best, {"candidates_scored": candidates_scored, "depth": depth}


def run_case(
    label: str,
    train: Sequence[WorldDef],
    holdout: Sequence[WorldDef],
    symbols: Sequence[Fragment],
    compression_bonus_weight: float = 12.0,
) -> Dict:
    best, stats = search(train, symbols, compression_bonus_weight=compression_bonus_weight)
    train_eval = evaluate(best.policy, train)
    holdout_eval = evaluate(best.policy, holdout)
    return {
        "label": label,
        "policy": best.policy,
        "symbols": list(symbols),
        "train": train_eval,
        "holdout": holdout_eval,
        "expanded_tokens": len(best.policy),
        "symbol_tokens": policy_tokens(best.policy, symbols),
        "candidates_scored": stats["candidates_scored"],
    }


def run_sequence_case(
    label: str,
    train: Sequence[WorldDef],
    holdout: Sequence[WorldDef],
    symbols: Sequence[Fragment],
    compression_bonus_weight: float = 12.0,
    binding_override: Dict[str, str] | None = None,
) -> Dict:
    best, stats = search_sequence(
        train,
        symbols,
        compression_bonus_weight=compression_bonus_weight,
        binding_override=binding_override,
    )
    train_eval = evaluate_sequence(best.policy, train, binding_override=binding_override)
    holdout_eval = evaluate_sequence(best.policy, holdout, binding_override=binding_override)
    return {
        "label": label,
        "policy": best.policy,
        "symbols": list(symbols),
        "train": train_eval,
        "holdout": holdout_eval,
        "expanded_tokens": len(best.policy),
        "symbol_tokens": policy_tokens(best.policy, symbols),
        "candidates_scored": stats["candidates_scored"],
        "max_expanded_tokens": stats["max_expanded_tokens"],
    }


def run_program_case(
    label: str,
    train: Sequence[WorldDef],
    holdout: Sequence[WorldDef],
    symbols: Sequence[ContextSymbol],
    compression_bonus_weight: float = 12.0,
) -> Dict:
    best, stats = search_program(train, symbols, compression_bonus_weight=compression_bonus_weight)
    train_eval = evaluate_program(best.program, train)
    holdout_eval = evaluate_program(best.program, holdout)
    flat_policy = flatten_program(best.program)
    flat_train_eval = evaluate(flat_policy, train)
    flat_holdout_eval = evaluate(flat_policy, holdout)
    return {
        "label": label,
        "program": best.program,
        "flat_policy": flat_policy,
        "symbols": list(symbols),
        "train": train_eval,
        "holdout": holdout_eval,
        "flat_train": flat_train_eval,
        "flat_holdout": flat_holdout_eval,
        "expanded_tokens": program_expanded_tokens(best.program),
        "symbol_tokens": program_symbol_tokens(best.program),
        "candidates_scored": stats["candidates_scored"],
    }


def run_flat_program_case(
    label: str,
    train: Sequence[WorldDef],
    holdout: Sequence[WorldDef],
    symbols: Sequence[ContextSymbol],
    compression_bonus_weight: float = 12.0,
) -> Dict:
    best, stats = search_flat_program(train, symbols, compression_bonus_weight=compression_bonus_weight)
    train_eval = evaluate_flat_program(best.program, train)
    holdout_eval = evaluate_flat_program(best.program, holdout)
    flat_policy = flatten_program(best.program)
    flat_train_eval = evaluate(flat_policy, train)
    flat_holdout_eval = evaluate(flat_policy, holdout)
    return {
        "label": label,
        "program": best.program,
        "flat_policy": flat_policy,
        "symbols": list(symbols),
        "train": train_eval,
        "holdout": holdout_eval,
        "flat_train": flat_train_eval,
        "flat_holdout": flat_holdout_eval,
        "expanded_tokens": program_expanded_tokens(best.program),
        "symbol_tokens": program_symbol_tokens(best.program),
        "candidates_scored": stats["candidates_scored"],
    }


def case_solved(result: Dict) -> int:
    return result["train"].solved + result["holdout"].solved


def run_random_abstract_sweep(
    attempts: Sequence[Attempt],
    symbol_count: int,
    base_seed: int,
    samples: int = RANDOM_ABSTRACT_SWEEP_COUNT,
) -> List[Dict]:
    rows = []
    for offset in range(samples):
        random_seed = base_seed + offset
        symbols = mine_random_abstract_symbols(attempts, symbol_count, seed=random_seed)
        result = run_program_case(
            f"Random abstract sweep seed {random_seed}",
            DESCENT_TRAIN,
            DESCENT_HOLDOUT,
            symbols,
        )
        result["random_seed"] = random_seed
        rows.append(result)
    return rows


def summarize_random_sweep(rows: Sequence[Dict]) -> Dict:
    solved = [case_solved(row) for row in rows]
    symbol_tokens = [row["symbol_tokens"] for row in rows]
    candidates = [row["candidates_scored"] for row in rows]
    best = max(rows, key=case_solved)
    return {
        "count": len(rows),
        "avg_solved": sum(solved) / len(solved),
        "min_solved": min(solved),
        "max_solved": max(solved),
        "avg_symbol_tokens": sum(symbol_tokens) / len(symbol_tokens),
        "avg_candidates": sum(candidates) / len(candidates),
        "best_seed": best["random_seed"],
        "best_program": best["program"],
    }


def primitive_priority_upper_bound(worlds: Sequence[WorldDef]) -> Dict:
    best = evaluate_policy_fast(tuple(), worlds)
    best_key = (
        best.solved,
        best.progress,
        -best.crashes,
        -best.steps,
        0,
        policy_text(best.policy),
    )
    policies = [tuple()]
    for length in range(1, len(PRIMITIVE_RULES) + 1):
        policies.extend(permutations(PRIMITIVE_RULES, length))
    candidates_scored = 0
    for policy in policies:
        canonical = canonical_policy(policy)
        attempt = evaluate_policy_fast(canonical, worlds)
        key = (
            attempt.solved,
            attempt.progress,
            -attempt.crashes,
            -attempt.steps,
            -len(canonical),
            policy_text(canonical),
        )
        candidates_scored += 1
        if key > best_key:
            best = attempt
            best_key = key
    return {
        "policy": best.policy,
        "result": best,
        "distinct_policies": candidates_scored,
    }


def count_canonical_forms(max_len: int = 8) -> int:
    capped = min(max_len, len(PRIMITIVE_RULES))
    count = 1
    for length in range(1, capped + 1):
        partial = 1
        for value in range(len(PRIMITIVE_RULES) - length + 1, len(PRIMITIVE_RULES) + 1):
            partial *= value
        count += partial
    return count


def validate_canonical_equivalence(policy: Fragment, worlds: Sequence[WorldDef]) -> bool:
    canonical = canonical_policy(policy)
    original = evaluate_policy_fast(policy, worlds)
    collapsed = evaluate_policy_fast(canonical, worlds)
    return (
        original.solved == collapsed.solved
        and original.progress == collapsed.progress
        and original.crashes == collapsed.crashes
        and original.steps == collapsed.steps
    )


def canonical_equivalence_smoke(worlds: Sequence[WorldDef]) -> bool:
    samples = [
        (PRIMITIVE_RULES[0], PRIMITIVE_RULES[0], PRIMITIVE_RULES[1], PRIMITIVE_RULES[1]),
        (PRIMITIVE_RULES[2], PRIMITIVE_RULES[0], PRIMITIVE_RULES[2], PRIMITIVE_RULES[3]),
        (PRIMITIVE_RULES[1], PRIMITIVE_RULES[2], PRIMITIVE_RULES[3], PRIMITIVE_RULES[0], PRIMITIVE_RULES[1]),
    ]
    return all(validate_canonical_equivalence(policy, worlds) for policy in samples)


def collect_sequence_attempts(worlds: Sequence[WorldDef], max_len: int = 6) -> List[Attempt]:
    attempts = []
    for length in range(1, max_len + 1):
        for policy in product(PRIMITIVE_RULES, repeat=length):
            attempts.append(evaluate_sequence(policy, worlds))
    return attempts


def sequence_language_diagnostic() -> Dict:
    attempts = collect_sequence_attempts(SEQUENCE_SOURCE_TRAIN, max_len=6)
    contrastive_symbols = mine_contrastive_symbols(attempts, max_symbols=6)
    passive_symbols = mine_passive_symbols(attempts, max_symbols=6)
    random_symbols = mine_random_symbols(len(contrastive_symbols) or 6, seed=9090)
    random_sweep = run_sequence_random_sweep(
        len(contrastive_symbols) or 6,
        base_seed=12000,
    )
    cases = [
        run_sequence_case("Sequence no vocabulary", SEQUENCE_TARGET_TRAIN, SEQUENCE_TARGET_HOLDOUT, []),
        run_sequence_case("Sequence passive symbols", SEQUENCE_TARGET_TRAIN, SEQUENCE_TARGET_HOLDOUT, passive_symbols),
        run_sequence_case("Sequence random symbols", SEQUENCE_TARGET_TRAIN, SEQUENCE_TARGET_HOLDOUT, random_symbols),
        run_sequence_case(
            "Sequence contrastive symbols",
            SEQUENCE_TARGET_TRAIN,
            SEQUENCE_TARGET_HOLDOUT,
            contrastive_symbols,
        ),
        run_sequence_case(
            "Sequence contrastive symbols no bonus",
            SEQUENCE_TARGET_TRAIN,
            SEQUENCE_TARGET_HOLDOUT,
            contrastive_symbols,
            compression_bonus_weight=0.0,
        ),
    ]
    upper_bound = primitive_sequence_upper_bound(
        SEQUENCE_TARGET_TRAIN + SEQUENCE_TARGET_HOLDOUT,
        max_len=6,
    )
    stress_suite = sequence_stress_diagnostic(contrastive_symbols, passive_symbols)
    contrastive_stress_suite = run_sequence_stress_suite(contrastive_symbols)
    passive_stress_suite = run_sequence_stress_suite(passive_symbols)
    random_stress_suite_sweep = run_sequence_stress_suite_random_sweep(
        len(contrastive_symbols) or 6,
    )
    train_selected_random_transfer = summarize_train_selected_random_transfer(
        random_stress_suite_sweep,
        contrastive_stress_suite,
    )
    selected_random_symbols = mine_random_symbols(
        len(contrastive_symbols) or 6,
        seed=train_selected_random_transfer["selected_seed"],
    )
    hard_no_vocab_suite = run_posthoc_hard_suite([])
    hard_contrastive_suite = run_posthoc_hard_suite(contrastive_symbols)
    hard_passive_suite = run_posthoc_hard_suite(passive_symbols)
    hard_selected_random_suite = run_posthoc_hard_suite(selected_random_symbols)
    hard_selected_random_suite["random_seed"] = train_selected_random_transfer["selected_seed"]
    hard_random_sweep = run_posthoc_hard_suite_random_sweep(len(contrastive_symbols) or 6)
    posthoc_hard_suite = summarize_posthoc_hard_suite(
        hard_contrastive_suite,
        hard_passive_suite,
        hard_no_vocab_suite,
        hard_selected_random_suite,
        hard_random_sweep,
    )
    long_random_stress_suite_sweep = run_sequence_stress_suite_random_sweep(
        len(contrastive_symbols) or 6,
        base_seed=40000,
        samples=SEQUENCE_LONG_RANDOM_SWEEP_COUNT,
        max_symbol_len=6,
    )
    binding_sensitivity = sequence_binding_sensitivity_diagnostic(contrastive_symbols)
    cross_motif_binding = sequence_cross_motif_binding_diagnostic(contrastive_symbols)
    symbol_budget = sequence_symbol_budget_diagnostic(attempts)
    miner_ablations = sequence_miner_ablation_diagnostic(attempts)
    return {
        "attempts": attempts,
        "contrastive_symbols": contrastive_symbols,
        "passive_symbols": passive_symbols,
        "random_symbols": random_symbols,
        "random_sweep": random_sweep,
        "cases": cases,
        "upper_bound": upper_bound,
        "stress_suite": stress_suite,
        "contrastive_stress_suite": contrastive_stress_suite,
        "passive_stress_suite": passive_stress_suite,
        "random_stress_suite_sweep": random_stress_suite_sweep,
        "train_selected_random_transfer": train_selected_random_transfer,
        "posthoc_hard_suite": posthoc_hard_suite,
        "long_random_stress_suite_sweep": long_random_stress_suite_sweep,
        "binding_sensitivity": binding_sensitivity,
        "cross_motif_binding": cross_motif_binding,
        "symbol_budget": symbol_budget,
        "miner_ablations": miner_ablations,
    }


def sequence_suite_for_motif(label: str, path: Fragment) -> Tuple[List[WorldDef], List[WorldDef]]:
    train = [
        sequence_world(f"{label}-train-{i}", path, "descent")
        for i in range(3)
    ]
    holdout = [
        sequence_world(f"{label}-holdout-{i}", path, "descent")
        for i in range(2)
    ]
    return train, holdout


def run_sequence_random_sweep_for_worlds(
    symbol_count: int,
    train: Sequence[WorldDef],
    holdout: Sequence[WorldDef],
    base_seed: int,
    samples: int = SEQUENCE_RANDOM_SWEEP_COUNT,
) -> List[Dict]:
    rows = []
    for offset in range(samples):
        random_seed = base_seed + offset
        symbols = mine_random_symbols(symbol_count, seed=random_seed)
        result = run_sequence_case(
            f"Sequence random sweep seed {random_seed}",
            train,
            holdout,
            symbols,
        )
        result["random_seed"] = random_seed
        rows.append(result)
    return rows


def run_sequence_random_sweep(
    symbol_count: int,
    base_seed: int,
    samples: int = SEQUENCE_RANDOM_SWEEP_COUNT,
) -> List[Dict]:
    return run_sequence_random_sweep_for_worlds(
        symbol_count,
        SEQUENCE_TARGET_TRAIN,
        SEQUENCE_TARGET_HOLDOUT,
        base_seed,
        samples=samples,
    )


def summarize_sequence_random_sweep(rows: Sequence[Dict]) -> Dict:
    solved = [case_solved(row) for row in rows]
    symbol_tokens = [row["symbol_tokens"] for row in rows]
    candidates = [row["candidates_scored"] for row in rows]
    max_solved = max(solved)
    best_rows = [row for row in rows if case_solved(row) == max_solved]
    best = min(
        best_rows,
        key=lambda row: (
            row["candidates_scored"],
            row["symbol_tokens"],
            row["expanded_tokens"],
            policy_text(row["policy"]),
        ),
    )
    return {
        "count": len(rows),
        "avg_solved": sum(solved) / len(solved),
        "min_solved": min(solved),
        "max_solved": max_solved,
        "avg_symbol_tokens": sum(symbol_tokens) / len(symbol_tokens),
        "avg_candidates": sum(candidates) / len(candidates),
        "best_seed": best["random_seed"],
        "best_policy": best["policy"],
        "best_candidates": best["candidates_scored"],
        "best_symbol_tokens": best["symbol_tokens"],
        "best_expanded_tokens": best["expanded_tokens"],
    }


def sequence_stress_diagnostic(
    contrastive_symbols: Sequence[Fragment],
    passive_symbols: Sequence[Fragment],
) -> List[Dict]:
    rows = []
    symbol_count = len(contrastive_symbols) or 6
    for index, (label, motif) in enumerate(SEQUENCE_STRESS_MOTIFS.items()):
        train, holdout = sequence_suite_for_motif(label, motif)
        no_vocab = run_sequence_case(f"{label} no vocabulary", train, holdout, [])
        passive = run_sequence_case(f"{label} passive symbols", train, holdout, passive_symbols)
        contrastive = run_sequence_case(
            f"{label} contrastive symbols",
            train,
            holdout,
            contrastive_symbols,
        )
        random_sweep = run_sequence_random_sweep_for_worlds(
            symbol_count,
            train,
            holdout,
            base_seed=12000 + index * 1000,
        )
        rows.append({
            "label": label,
            "path": motif,
            "no_vocab": no_vocab,
            "passive": passive,
            "contrastive": contrastive,
            "random_sweep": random_sweep,
            "random_summary": summarize_sequence_random_sweep(random_sweep),
        })
    return rows


def run_sequence_motif_suite(
    symbols: Sequence[Fragment],
    motif_labels: Sequence[str],
    binding_override: Dict[str, str] | None = None,
    motif_map: Dict[str, Fragment] | None = None,
) -> Dict:
    motifs = motif_map or SEQUENCE_STRESS_MOTIFS
    rows = []
    train_solved = 0
    train_total = 0
    holdout_solved = 0
    holdout_total = 0
    total_solved = 0
    total_candidates = 0
    total_symbol_tokens = 0
    for label in motif_labels:
        motif = motifs[label]
        train, holdout = sequence_suite_for_motif(label, motif)
        result = run_sequence_case(label, train, holdout, symbols, binding_override=binding_override)
        train_solved += result["train"].solved
        train_total += result["train"].total
        holdout_solved += result["holdout"].solved
        holdout_total += result["holdout"].total
        total_solved += case_solved(result)
        total_candidates += result["candidates_scored"]
        total_symbol_tokens += result["symbol_tokens"]
        rows.append(result)
    return {
        "rows": rows,
        "train_solved": train_solved,
        "train_total": train_total,
        "holdout_solved": holdout_solved,
        "holdout_total": holdout_total,
        "total_solved": total_solved,
        "total_candidates": total_candidates,
        "total_symbol_tokens": total_symbol_tokens,
    }


def run_sequence_stress_suite(
    symbols: Sequence[Fragment],
    binding_override: Dict[str, str] | None = None,
) -> Dict:
    return run_sequence_motif_suite(
        symbols,
        tuple(SEQUENCE_STRESS_MOTIFS),
        binding_override=binding_override,
    )


def sequence_binding_sensitivity_diagnostic(symbols: Sequence[Fragment]) -> List[Dict]:
    rows = []
    for order in permutations(range(len(DESCENT_ROLE_PAIRS))):
        role_order = tuple(order)
        suite = run_sequence_stress_suite(
            symbols,
            binding_override=descent_binding_from_role_order(role_order),
        )
        rows.append({
            "role_order": role_order,
            "is_hand_defined": role_order == HAND_DEFINED_DESCENT_ROLE_ORDER,
            "suite": suite,
        })
    return rows


def binding_suite_detail(row: Dict) -> str:
    suite = row["suite"]
    return (
        f"{role_order_text(row['role_order'])}:"
        f"{suite['total_solved']}/25,"
        f"{suite['total_candidates']}cand,"
        f"{suite['total_symbol_tokens']}tok"
    )


def cross_motif_binding_detail(row: Dict) -> str:
    train_suite = row["train_suite"]
    holdout_suite = row["holdout_suite"]
    train_total = train_suite["train_total"] + train_suite["holdout_total"]
    holdout_total = holdout_suite["train_total"] + holdout_suite["holdout_total"]
    return (
        f"{role_order_text(row['role_order'])}:"
        f"train {train_suite['total_solved']}/{train_total},"
        f"holdout {holdout_suite['total_solved']}/{holdout_total},"
        f"{train_suite['total_candidates']}+{holdout_suite['total_candidates']}cand,"
        f"{train_suite['total_symbol_tokens']}+{holdout_suite['total_symbol_tokens']}tok"
    )


def binding_rank_key(row: Dict) -> Tuple[int, int, int, str]:
    suite = row["suite"]
    return (
        -suite["total_solved"],
        suite["total_symbol_tokens"],
        suite["total_candidates"],
        role_order_text(row["role_order"]),
    )


def summarize_sequence_binding_sensitivity(rows: Sequence[Dict]) -> Dict:
    best_solved = max(row["suite"]["total_solved"] for row in rows)
    best_tie_count = sum(row["suite"]["total_solved"] == best_solved for row in rows)
    hand_defined = next(row for row in rows if row["is_hand_defined"])
    best_rows = [
        row for row in rows
        if row["suite"]["total_solved"] == best_solved
    ]
    best = min(
        best_rows,
        key=lambda row: (
            row["suite"]["total_symbol_tokens"],
            row["suite"]["total_candidates"],
            role_order_text(row["role_order"]),
        ),
    )
    best_train_solved = max(row["suite"]["train_solved"] for row in rows)
    train_tie_count = sum(row["suite"]["train_solved"] == best_train_solved for row in rows)
    train_best_rows = [
        row for row in rows
        if row["suite"]["train_solved"] == best_train_solved
    ]
    train_selected = min(
        train_best_rows,
        key=lambda row: (
            row["suite"]["total_symbol_tokens"],
            row["suite"]["total_candidates"],
            role_order_text(row["role_order"]),
        ),
    )
    better_than_hand = sum(
        (
            row["suite"]["total_solved"],
            -row["suite"]["total_symbol_tokens"],
            -row["suite"]["total_candidates"],
        )
        > (
            hand_defined["suite"]["total_solved"],
            -hand_defined["suite"]["total_symbol_tokens"],
            -hand_defined["suite"]["total_candidates"],
        )
        for row in rows
    )
    better_than_hand_rows = [
        row for row in rows
        if (
            row["suite"]["total_solved"],
            -row["suite"]["total_symbol_tokens"],
            -row["suite"]["total_candidates"],
        )
        > (
            hand_defined["suite"]["total_solved"],
            -hand_defined["suite"]["total_symbol_tokens"],
            -hand_defined["suite"]["total_candidates"],
        )
    ]
    return {
        "count": len(rows),
        "best_solved": best_solved,
        "best_tie_count": best_tie_count,
        "best_tie_details": tuple(
            binding_suite_detail(row)
            for row in sorted(best_rows, key=binding_rank_key)
        ),
        "best_role_order": best["role_order"],
        "best_candidates": best["suite"]["total_candidates"],
        "best_symbol_tokens": best["suite"]["total_symbol_tokens"],
        "hand_defined_solved": hand_defined["suite"]["total_solved"],
        "hand_defined_train_solved": hand_defined["suite"]["train_solved"],
        "hand_defined_train_total": hand_defined["suite"]["train_total"],
        "hand_defined_holdout_solved": hand_defined["suite"]["holdout_solved"],
        "hand_defined_holdout_total": hand_defined["suite"]["holdout_total"],
        "hand_defined_candidates": hand_defined["suite"]["total_candidates"],
        "hand_defined_symbol_tokens": hand_defined["suite"]["total_symbol_tokens"],
        "train_selected_role_order": train_selected["role_order"],
        "train_selected_train_solved": train_selected["suite"]["train_solved"],
        "train_selected_train_total": train_selected["suite"]["train_total"],
        "train_selected_holdout_solved": train_selected["suite"]["holdout_solved"],
        "train_selected_holdout_total": train_selected["suite"]["holdout_total"],
        "train_selected_total_solved": train_selected["suite"]["total_solved"],
        "train_selected_candidates": train_selected["suite"]["total_candidates"],
        "train_selected_symbol_tokens": train_selected["suite"]["total_symbol_tokens"],
        "train_tie_count": train_tie_count,
        "train_tie_details": tuple(
            binding_suite_detail(row)
            for row in sorted(train_best_rows, key=binding_rank_key)
        ),
        "better_than_hand": better_than_hand,
        "better_than_hand_details": tuple(
            binding_suite_detail(row)
            for row in sorted(better_than_hand_rows, key=binding_rank_key)
        ),
    }


def sequence_cross_motif_binding_diagnostic(symbols: Sequence[Fragment]) -> List[Dict]:
    rows = []
    for order in permutations(range(len(DESCENT_ROLE_PAIRS))):
        role_order = tuple(order)
        binding = descent_binding_from_role_order(role_order)
        train_suite = run_sequence_motif_suite(
            symbols,
            BINDING_TRAIN_MOTIFS,
            binding_override=binding,
        )
        holdout_suite = run_sequence_motif_suite(
            symbols,
            BINDING_HOLDOUT_MOTIFS,
            binding_override=binding,
        )
        rows.append({
            "role_order": role_order,
            "is_hand_defined": role_order == HAND_DEFINED_DESCENT_ROLE_ORDER,
            "train_suite": train_suite,
            "holdout_suite": holdout_suite,
        })
    return rows


def summarize_sequence_cross_motif_binding(rows: Sequence[Dict]) -> Dict:
    hand_defined = next(row for row in rows if row["is_hand_defined"])
    best_train_solved = max(row["train_suite"]["total_solved"] for row in rows)
    train_tie_count = sum(
        row["train_suite"]["total_solved"] == best_train_solved
        for row in rows
    )
    train_best_rows = [
        row for row in rows
        if row["train_suite"]["total_solved"] == best_train_solved
    ]
    train_selected = min(
        train_best_rows,
        key=lambda row: (
            row["train_suite"]["total_symbol_tokens"],
            row["train_suite"]["total_candidates"],
            role_order_text(row["role_order"]),
        ),
    )
    train_tie_rows = sorted(
        train_best_rows,
        key=lambda row: (
            -row["train_suite"]["total_solved"],
            -row["holdout_suite"]["total_solved"],
            row["train_suite"]["total_symbol_tokens"] + row["holdout_suite"]["total_symbol_tokens"],
            row["train_suite"]["total_candidates"] + row["holdout_suite"]["total_candidates"],
            role_order_text(row["role_order"]),
        ),
    )
    return {
        "count": len(rows),
        "train_motifs": BINDING_TRAIN_MOTIFS,
        "holdout_motifs": BINDING_HOLDOUT_MOTIFS,
        "train_tie_count": train_tie_count,
        "train_tie_details": tuple(
            cross_motif_binding_detail(row)
            for row in train_tie_rows
        ),
        "hand_defined_role_order": hand_defined["role_order"],
        "hand_defined_train_solved": hand_defined["train_suite"]["total_solved"],
        "hand_defined_train_total": hand_defined["train_suite"]["train_total"] + hand_defined["train_suite"]["holdout_total"],
        "hand_defined_holdout_solved": hand_defined["holdout_suite"]["total_solved"],
        "hand_defined_holdout_total": hand_defined["holdout_suite"]["train_total"] + hand_defined["holdout_suite"]["holdout_total"],
        "hand_defined_train_candidates": hand_defined["train_suite"]["total_candidates"],
        "hand_defined_holdout_candidates": hand_defined["holdout_suite"]["total_candidates"],
        "hand_defined_train_symbol_tokens": hand_defined["train_suite"]["total_symbol_tokens"],
        "hand_defined_holdout_symbol_tokens": hand_defined["holdout_suite"]["total_symbol_tokens"],
        "train_selected_role_order": train_selected["role_order"],
        "train_selected_train_solved": train_selected["train_suite"]["total_solved"],
        "train_selected_train_total": train_selected["train_suite"]["train_total"] + train_selected["train_suite"]["holdout_total"],
        "train_selected_holdout_solved": train_selected["holdout_suite"]["total_solved"],
        "train_selected_holdout_total": train_selected["holdout_suite"]["train_total"] + train_selected["holdout_suite"]["holdout_total"],
        "train_selected_train_candidates": train_selected["train_suite"]["total_candidates"],
        "train_selected_holdout_candidates": train_selected["holdout_suite"]["total_candidates"],
        "train_selected_train_symbol_tokens": train_selected["train_suite"]["total_symbol_tokens"],
        "train_selected_holdout_symbol_tokens": train_selected["holdout_suite"]["total_symbol_tokens"],
    }


def run_sequence_stress_suite_random_sweep(
    symbol_count: int,
    base_seed: int = 22000,
    samples: int = SEQUENCE_SUITE_RANDOM_SWEEP_COUNT,
    max_symbol_len: int = 3,
) -> List[Dict]:
    rows = []
    for offset in range(samples):
        random_seed = base_seed + offset
        symbols = mine_random_symbols(symbol_count, seed=random_seed, max_len=max_symbol_len)
        result = run_sequence_stress_suite(symbols)
        result["random_seed"] = random_seed
        result["symbols"] = symbols
        result["max_symbol_len"] = max_symbol_len
        rows.append(result)
    return rows


def summarize_sequence_stress_suite_random_sweep(rows: Sequence[Dict]) -> Dict:
    solved = [row["total_solved"] for row in rows]
    candidates = [row["total_candidates"] for row in rows]
    symbol_tokens = [row["total_symbol_tokens"] for row in rows]
    max_solved = max(solved)
    best_rows = [row for row in rows if row["total_solved"] == max_solved]
    best = min(
        best_rows,
        key=lambda row: (
            row["total_candidates"],
            row["total_symbol_tokens"],
            row["random_seed"],
        ),
    )
    return {
        "count": len(rows),
        "avg_solved": sum(solved) / len(solved),
        "min_solved": min(solved),
        "max_solved": max_solved,
        "avg_candidates": sum(candidates) / len(candidates),
        "avg_symbol_tokens": sum(symbol_tokens) / len(symbol_tokens),
        "best_seed": best["random_seed"],
        "best_candidates": best["total_candidates"],
        "best_symbol_tokens": best["total_symbol_tokens"],
        "best_symbols": best["symbols"],
    }


def stress_suite_motif_split(suite: Dict, motif_labels: Sequence[str]) -> Dict:
    motif_set = set(motif_labels)
    rows = [row for row in suite["rows"] if row["label"] in motif_set]
    return {
        "motifs": tuple(motif_labels),
        "total_solved": sum(case_solved(row) for row in rows),
        "total_possible": sum(row["train"].total + row["holdout"].total for row in rows),
        "total_candidates": sum(row["candidates_scored"] for row in rows),
        "total_symbol_tokens": sum(row["symbol_tokens"] for row in rows),
    }


def random_transfer_detail(row: Dict) -> str:
    return (
        f"{row['random_seed']}:"
        f"train {row['train_split']['total_solved']}/{row['train_split']['total_possible']},"
        f"holdout {row['holdout_split']['total_solved']}/{row['holdout_split']['total_possible']},"
        f"{row['train_split']['total_candidates']}+{row['holdout_split']['total_candidates']}cand,"
        f"{row['train_split']['total_symbol_tokens']}+{row['holdout_split']['total_symbol_tokens']}tok"
    )


def summarize_train_selected_random_transfer(
    random_rows: Sequence[Dict],
    contrastive_suite: Dict,
) -> Dict:
    scored_rows = []
    for row in random_rows:
        train_split = stress_suite_motif_split(row, BINDING_TRAIN_MOTIFS)
        holdout_split = stress_suite_motif_split(row, BINDING_HOLDOUT_MOTIFS)
        scored = dict(row)
        scored["train_split"] = train_split
        scored["holdout_split"] = holdout_split
        scored_rows.append(scored)

    contrastive_train = stress_suite_motif_split(contrastive_suite, BINDING_TRAIN_MOTIFS)
    contrastive_holdout = stress_suite_motif_split(contrastive_suite, BINDING_HOLDOUT_MOTIFS)
    best_train_solved = max(row["train_split"]["total_solved"] for row in scored_rows)
    train_best_rows = [
        row for row in scored_rows
        if row["train_split"]["total_solved"] == best_train_solved
    ]
    selected = min(
        train_best_rows,
        key=lambda row: (
            row["train_split"]["total_symbol_tokens"],
            row["train_split"]["total_candidates"],
            row["holdout_split"]["total_symbol_tokens"],
            row["holdout_split"]["total_candidates"],
            row["random_seed"],
        ),
    )
    full_transfer_count = sum(
        row["train_split"]["total_solved"] == row["train_split"]["total_possible"]
        and row["holdout_split"]["total_solved"] == row["holdout_split"]["total_possible"]
        for row in scored_rows
    )
    holdout_solved = [row["holdout_split"]["total_solved"] for row in scored_rows]
    selected_holdout = selected["holdout_split"]["total_solved"]
    holdout_at_least_selected = sum(
        row["holdout_split"]["total_solved"] >= selected_holdout
        for row in scored_rows
    )
    train_tie_rows = sorted(
        train_best_rows,
        key=lambda row: (
            -row["holdout_split"]["total_solved"],
            row["train_split"]["total_symbol_tokens"],
            row["train_split"]["total_candidates"],
            row["holdout_split"]["total_symbol_tokens"],
            row["holdout_split"]["total_candidates"],
            row["random_seed"],
        ),
    )
    return {
        "count": len(scored_rows),
        "train_motifs": BINDING_TRAIN_MOTIFS,
        "holdout_motifs": BINDING_HOLDOUT_MOTIFS,
        "contrastive_train_solved": contrastive_train["total_solved"],
        "contrastive_train_total": contrastive_train["total_possible"],
        "contrastive_train_candidates": contrastive_train["total_candidates"],
        "contrastive_train_symbol_tokens": contrastive_train["total_symbol_tokens"],
        "contrastive_holdout_solved": contrastive_holdout["total_solved"],
        "contrastive_holdout_total": contrastive_holdout["total_possible"],
        "contrastive_holdout_candidates": contrastive_holdout["total_candidates"],
        "contrastive_holdout_symbol_tokens": contrastive_holdout["total_symbol_tokens"],
        "selected_seed": selected["random_seed"],
        "selected_train_solved": selected["train_split"]["total_solved"],
        "selected_train_total": selected["train_split"]["total_possible"],
        "selected_train_candidates": selected["train_split"]["total_candidates"],
        "selected_train_symbol_tokens": selected["train_split"]["total_symbol_tokens"],
        "selected_holdout_solved": selected["holdout_split"]["total_solved"],
        "selected_holdout_total": selected["holdout_split"]["total_possible"],
        "selected_holdout_candidates": selected["holdout_split"]["total_candidates"],
        "selected_holdout_symbol_tokens": selected["holdout_split"]["total_symbol_tokens"],
        "best_train_solved": best_train_solved,
        "train_tie_count": len(train_best_rows),
        "train_tie_details": tuple(
            random_transfer_detail(row)
            for row in train_tie_rows[:8]
        ),
        "full_transfer_count": full_transfer_count,
        "avg_holdout_solved": sum(holdout_solved) / len(holdout_solved),
        "max_holdout_solved": max(holdout_solved),
        "holdout_at_least_selected": holdout_at_least_selected,
    }


def run_posthoc_hard_suite(symbols: Sequence[Fragment]) -> Dict:
    return run_sequence_motif_suite(
        symbols,
        tuple(SEQUENCE_POSTHOC_HARD_MOTIFS),
        motif_map=SEQUENCE_POSTHOC_HARD_MOTIFS,
    )


def run_posthoc_hard_suite_random_sweep(
    symbol_count: int,
    base_seed: int = 50000,
    samples: int = SEQUENCE_HARD_RANDOM_SWEEP_COUNT,
) -> List[Dict]:
    rows = []
    for offset in range(samples):
        random_seed = base_seed + offset
        symbols = mine_random_symbols(symbol_count, seed=random_seed)
        result = run_posthoc_hard_suite(symbols)
        result["random_seed"] = random_seed
        result["symbols"] = symbols
        rows.append(result)
    return rows


def summarize_posthoc_hard_suite(
    contrastive_suite: Dict,
    passive_suite: Dict,
    no_vocab_suite: Dict,
    selected_random_suite: Dict,
    random_rows: Sequence[Dict],
) -> Dict:
    random_solved = [row["total_solved"] for row in random_rows]
    random_tokens = [row["total_symbol_tokens"] for row in random_rows]
    best_solved = max(random_solved)
    best_rows = [row for row in random_rows if row["total_solved"] == best_solved]
    best = min(
        best_rows,
        key=lambda row: (
            row["total_symbol_tokens"],
            row["total_candidates"],
            row["random_seed"],
        ),
    )
    return {
        "motifs": tuple(SEQUENCE_POSTHOC_HARD_MOTIFS),
        "total_possible": contrastive_suite["train_total"] + contrastive_suite["holdout_total"],
        "contrastive_solved": contrastive_suite["total_solved"],
        "contrastive_candidates": contrastive_suite["total_candidates"],
        "contrastive_symbol_tokens": contrastive_suite["total_symbol_tokens"],
        "passive_solved": passive_suite["total_solved"],
        "passive_candidates": passive_suite["total_candidates"],
        "passive_symbol_tokens": passive_suite["total_symbol_tokens"],
        "no_vocab_solved": no_vocab_suite["total_solved"],
        "no_vocab_candidates": no_vocab_suite["total_candidates"],
        "no_vocab_symbol_tokens": no_vocab_suite["total_symbol_tokens"],
        "selected_random_seed": selected_random_suite["random_seed"],
        "selected_random_solved": selected_random_suite["total_solved"],
        "selected_random_candidates": selected_random_suite["total_candidates"],
        "selected_random_symbol_tokens": selected_random_suite["total_symbol_tokens"],
        "random_count": len(random_rows),
        "random_avg_solved": sum(random_solved) / len(random_solved),
        "random_min_solved": min(random_solved),
        "random_max_solved": best_solved,
        "random_avg_symbol_tokens": sum(random_tokens) / len(random_tokens),
        "random_best_seed": best["random_seed"],
        "random_best_candidates": best["total_candidates"],
        "random_best_symbol_tokens": best["total_symbol_tokens"],
        "random_full_transfer_count": sum(
            row["total_solved"] == contrastive_suite["total_solved"]
            for row in random_rows
        ),
    }


def sequence_symbol_budget_diagnostic(attempts: Sequence[Attempt]) -> List[Dict]:
    rows = []
    for max_symbols in (6, 10):
        symbols = mine_contrastive_symbols(attempts, max_symbols=max_symbols)
        suite = run_sequence_stress_suite(symbols)
        rows.append({
            "max_symbols": max_symbols,
            "symbol_count": len(symbols),
            "symbols": symbols,
            "suite": suite,
        })
    return rows


def sequence_miner_ablation_diagnostic(attempts: Sequence[Attempt]) -> List[Dict]:
    miners = [
        ("transition-signature contrastive", mine_contrastive_symbols),
        ("trace-only contrastive", mine_trace_contrastive_symbols),
        ("trace-compression frequency", mine_trace_compression_symbols),
        ("long trace contrastive <=6", mine_sequence_long_trace_contrastive_symbols),
    ]
    rows = []
    for label, miner in miners:
        symbols = miner(attempts, max_symbols=6)
        suite = run_sequence_stress_suite(symbols)
        rows.append({
            "label": label,
            "symbols": symbols,
            "suite": suite,
        })
    return rows


def primitive_sequence_upper_bound(worlds: Sequence[WorldDef], max_len: int = 6) -> Dict:
    best = evaluate_sequence(tuple(), worlds)
    best_key = (best.solved, best.progress, -best.crashes, -best.steps, 0, policy_text(best.policy))
    candidates_scored = 1
    for length in range(1, max_len + 1):
        for policy in product(PRIMITIVE_RULES, repeat=length):
            attempt = evaluate_sequence(policy, worlds)
            key = (
                attempt.solved,
                attempt.progress,
                -attempt.crashes,
                -attempt.steps,
                -len(policy),
                policy_text(policy),
            )
            candidates_scored += 1
            if key > best_key:
                best = attempt
                best_key = key
    return {
        "policy": best.policy,
        "result": best,
        "max_len": max_len,
        "candidates_scored": candidates_scored,
    }


def print_symbols(label: str, symbols: Sequence[Fragment]) -> None:
    print(f"\n  {label} ({len(symbols)} symbols):")
    for i, symbol in enumerate(symbols):
        print(f"    &{label[0].lower()}{i}: {policy_text(symbol)}")


def print_context_symbols(label: str, symbols: Sequence[ContextSymbol]) -> None:
    print(f"\n  {label} ({len(symbols)} context symbols):")
    for symbol in symbols:
        print(f"    &{symbol.name}: trigger={trigger_text(symbol.trigger)} then {policy_text(symbol.fragment)}")


def print_case(result: Dict) -> None:
    solved = result["train"].solved + result["holdout"].solved
    total = result["train"].total + result["holdout"].total
    print(f"\n  {result['label']}")
    print(f"    solved: train {result['train'].solved}/{result['train'].total}, "
          f"holdout {result['holdout'].solved}/{result['holdout'].total}, total {solved}/{total}")
    print(f"    tokens: expanded {result['expanded_tokens']}, symbol-compressed {result['symbol_tokens']}")
    print(f"    search: {result['candidates_scored']} candidates scored")
    if "program" in result:
        print(f"    program: {program_text(result['program'])}")
        flat_solved = result["flat_train"].solved + result["flat_holdout"].solved
        flat_total = result["flat_train"].total + result["flat_holdout"].total
        print(f"    flat equivalent: {flat_solved}/{flat_total}, {policy_text(result['flat_policy'])}")
    else:
        print(f"    policy: {policy_text(result['policy'])}")


def run_trial(seed: int, verbose: bool = False) -> Dict:
    attempts = collect_attempts(GRID_TRAIN, count=900, seed=seed)
    contrastive_symbols = mine_contrastive_symbols(attempts)
    passive_symbols = mine_passive_symbols(attempts)
    random_symbols = mine_random_symbols(len(contrastive_symbols) or 6, seed=seed + 1000)
    contrastive_context_symbols = mine_contrastive_context_symbols(attempts)
    passive_context_symbols = mine_passive_context_symbols(attempts)
    random_context_symbols = mine_random_context_symbols(
        attempts,
        len(contrastive_context_symbols) or 6,
        seed=seed + 2000,
    )
    contrastive_abstract_symbols = mine_contrastive_abstract_symbols(attempts)
    passive_abstract_symbols = mine_passive_abstract_symbols(attempts)
    random_abstract_symbols = mine_random_abstract_symbols(
        attempts,
        len(contrastive_abstract_symbols) or 6,
        seed=seed + 3000,
    )
    contrastive_abstract_always_on_symbols = force_always_on_symbols(
        contrastive_abstract_symbols,
        "cao",
    )
    random_abstract_always_on_symbols = force_always_on_symbols(
        random_abstract_symbols,
        "rao",
    )
    source_free_random_symbols = mine_source_free_random_symbols(
        len(contrastive_abstract_symbols) or 6,
        seed=seed + 5000,
    )
    always_on_random_symbols = mine_always_on_random_symbols(
        len(contrastive_abstract_symbols) or 6,
        seed=seed + 6000,
    )
    always_on_flat_symbols = [symbol.fragment for symbol in always_on_random_symbols]
    random_abstract_sweep = run_random_abstract_sweep(
        attempts,
        len(contrastive_abstract_symbols) or 6,
        base_seed=seed + 4000,
    )

    cases = [
        run_case("No vocabulary", DESCENT_TRAIN, DESCENT_HOLDOUT, []),
        run_case("Same search without learned symbols", DESCENT_TRAIN, DESCENT_HOLDOUT, []),
        run_case("Passive observation-only symbols", DESCENT_TRAIN, DESCENT_HOLDOUT, passive_symbols),
        run_case("Random reusable macros", DESCENT_TRAIN, DESCENT_HOLDOUT, random_symbols),
        run_case("Contrastive success-vs-failure symbols", DESCENT_TRAIN, DESCENT_HOLDOUT, contrastive_symbols),
        run_program_case("Passive context-gated symbols", DESCENT_TRAIN, DESCENT_HOLDOUT, passive_context_symbols),
        run_program_case("Random context-gated macros", DESCENT_TRAIN, DESCENT_HOLDOUT, random_context_symbols),
        run_program_case("Contrastive context-gated symbols", DESCENT_TRAIN, DESCENT_HOLDOUT, contrastive_context_symbols),
        run_program_case("Passive abstract-trigger symbols", DESCENT_TRAIN, DESCENT_HOLDOUT, passive_abstract_symbols),
        run_program_case("Random abstract-trigger macros", DESCENT_TRAIN, DESCENT_HOLDOUT, random_abstract_symbols),
        run_flat_program_case(
            "Random abstract symbols flat-preserving executor",
            DESCENT_TRAIN,
            DESCENT_HOLDOUT,
            random_abstract_symbols,
        ),
        run_program_case(
            "Random abstract fragments always-on",
            DESCENT_TRAIN,
            DESCENT_HOLDOUT,
            random_abstract_always_on_symbols,
        ),
        run_program_case("Contrastive abstract-trigger symbols", DESCENT_TRAIN, DESCENT_HOLDOUT, contrastive_abstract_symbols),
        run_flat_program_case(
            "Contrastive abstract symbols flat-preserving executor",
            DESCENT_TRAIN,
            DESCENT_HOLDOUT,
            contrastive_abstract_symbols,
        ),
        run_program_case(
            "Contrastive abstract fragments always-on",
            DESCENT_TRAIN,
            DESCENT_HOLDOUT,
            contrastive_abstract_always_on_symbols,
        ),
        run_program_case("Source-free random-trigger macros", DESCENT_TRAIN, DESCENT_HOLDOUT, source_free_random_symbols),
        run_program_case("Always-on random macros", DESCENT_TRAIN, DESCENT_HOLDOUT, always_on_random_symbols),
        run_program_case(
            "Random abstract-trigger macros no bonus",
            DESCENT_TRAIN,
            DESCENT_HOLDOUT,
            random_abstract_symbols,
            compression_bonus_weight=0.0,
        ),
        run_program_case(
            "Always-on random macros no bonus",
            DESCENT_TRAIN,
            DESCENT_HOLDOUT,
            always_on_random_symbols,
            compression_bonus_weight=0.0,
        ),
        run_case("Always-on random flat macros", DESCENT_TRAIN, DESCENT_HOLDOUT, always_on_flat_symbols),
        run_case(
            "Always-on random flat macros no bonus",
            DESCENT_TRAIN,
            DESCENT_HOLDOUT,
            always_on_flat_symbols,
            compression_bonus_weight=0.0,
        ),
    ]

    if verbose:
        best_attempt = max(attempts, key=lambda a: a.score)
        worst_attempt = min(attempts, key=lambda a: a.score)
        print(f"  Attempts: {len(attempts)}")
        print(f"  Best source attempt: {best_attempt.solved}/{best_attempt.total} solved, "
              f"progress {best_attempt.progress}, crashes {best_attempt.crashes}")
        print(f"    {policy_text(best_attempt.policy)}")
        print(f"  Worst source attempt: {worst_attempt.solved}/{worst_attempt.total} solved, "
              f"progress {worst_attempt.progress}, crashes {worst_attempt.crashes}")
        print(f"    {policy_text(worst_attempt.policy)}")
        print_symbols("contrastive", contrastive_symbols)
        print_symbols("passive", passive_symbols)
        print_symbols("random", random_symbols)
        print_context_symbols("contrastive-context", contrastive_context_symbols)
        print_context_symbols("passive-context", passive_context_symbols)
        print_context_symbols("random-context", random_context_symbols)
        print_context_symbols("contrastive-abstract", contrastive_abstract_symbols)
        print_context_symbols("passive-abstract", passive_abstract_symbols)
        print_context_symbols("random-abstract", random_abstract_symbols)
        print_context_symbols("random-abstract-always-on", random_abstract_always_on_symbols)
        print_context_symbols("source-free-random", source_free_random_symbols)
        print_context_symbols("always-on-random", always_on_random_symbols)
        print_context_symbols("contrastive-abstract-always-on", contrastive_abstract_always_on_symbols)
        sweep_summary = summarize_random_sweep(random_abstract_sweep)
        print("\n  random-abstract sweep "
              f"({sweep_summary['count']} seeds): avg solved {sweep_summary['avg_solved']:.2f}/8, "
              f"range {sweep_summary['min_solved']}-{sweep_summary['max_solved']}/8, "
              f"best seed {sweep_summary['best_seed']}")
        print(f"    best sweep program: {program_text(sweep_summary['best_program'])}")

    return {
        "seed": seed,
        "attempts": attempts,
        "contrastive_symbols": contrastive_symbols,
        "passive_symbols": passive_symbols,
        "random_symbols": random_symbols,
        "contrastive_context_symbols": contrastive_context_symbols,
        "passive_context_symbols": passive_context_symbols,
        "random_context_symbols": random_context_symbols,
        "contrastive_abstract_symbols": contrastive_abstract_symbols,
        "passive_abstract_symbols": passive_abstract_symbols,
        "random_abstract_symbols": random_abstract_symbols,
        "contrastive_abstract_always_on_symbols": contrastive_abstract_always_on_symbols,
        "random_abstract_always_on_symbols": random_abstract_always_on_symbols,
        "source_free_random_symbols": source_free_random_symbols,
        "always_on_random_symbols": always_on_random_symbols,
        "always_on_flat_symbols": always_on_flat_symbols,
        "random_abstract_sweep": random_abstract_sweep,
        "cases": cases,
    }


def aggregate_trials(trials: Sequence[Dict]) -> List[Dict]:
    labels = [case["label"] for case in trials[0]["cases"]]
    rows = []
    for label in labels:
        matching = [
            case
            for trial in trials
            for case in trial["cases"]
            if case["label"] == label
        ]
        solved = [case["train"].solved + case["holdout"].solved for case in matching]
        symbol_tokens = [case["symbol_tokens"] for case in matching]
        expanded_tokens = [case["expanded_tokens"] for case in matching]
        candidates = [case["candidates_scored"] for case in matching]
        row = {
            "label": label,
            "avg_solved": sum(solved) / len(solved),
            "best_solved": max(solved),
            "avg_symbol_tokens": sum(symbol_tokens) / len(symbol_tokens),
            "avg_expanded_tokens": sum(expanded_tokens) / len(expanded_tokens),
            "avg_candidates": sum(candidates) / len(candidates),
        }
        if "program" in matching[0]:
            flat_solved = [
                case["flat_train"].solved + case["flat_holdout"].solved
                for case in matching
            ]
            row["avg_flat_solved"] = sum(flat_solved) / len(flat_solved)
            row["best_flat_solved"] = max(flat_solved)
        rows.append(row)
    return rows


def aggregate_random_sweeps(trials: Sequence[Dict]) -> Dict:
    rows = [
        row
        for trial in trials
        for row in trial["random_abstract_sweep"]
    ]
    return summarize_random_sweep(rows)


def main() -> None:
    print("\n========================================================================")
    print("  GlyphCode v6.0 - Attempt-Based Contrastive Compression")
    print("========================================================================")
    print("\n  Source domain: Grid action/sensor names")
    print("  Target domain: Descent action/sensor names")
    print("  Shared names:", set(GRID_BINDING.values()) & set(DESCENT_BINDING.values()) or "none")
    print("  Caveat: role slots are still hand-defined; this is not the final proof.")

    print("\n========================================================================")
    print("  Step 1: Attempt strategies in source worlds")
    print("========================================================================")
    primary_trial = run_trial(seed=42, verbose=True)

    print("\n========================================================================")
    print("  Step 2: Transfer search in target worlds")
    print("========================================================================")
    cases = primary_trial["cases"]
    for case in cases:
        print_case(case)

    print("\n========================================================================")
    print("  Step 3: Multi-seed check")
    print("========================================================================")
    seeds = [42, 43, 44, 45, 46]
    trials = [primary_trial] + [run_trial(seed=seed) for seed in seeds[1:]]
    aggregate = aggregate_trials(trials)
    for row in aggregate:
        flat_suffix = ""
        if "avg_flat_solved" in row:
            flat_suffix = f", flat avg {row['avg_flat_solved']:.2f}/8"
        print(f"  {row['label']}: avg solved {row['avg_solved']:.2f}/8, "
              f"best {row['best_solved']}/8{flat_suffix}, "
              f"avg symbol tok {row['avg_symbol_tokens']:.2f}, avg scored {row['avg_candidates']:.1f}")

    print("\n========================================================================")
    print("  Step 4: Random abstract-control sweep")
    print("========================================================================")
    sweep_summary = aggregate_random_sweeps(trials)
    print(f"  Random abstract sweep: {sweep_summary['count']} random seeds, "
          f"avg solved {sweep_summary['avg_solved']:.2f}/8, "
          f"range {sweep_summary['min_solved']}-{sweep_summary['max_solved']}/8, "
          f"avg symbol tok {sweep_summary['avg_symbol_tokens']:.2f}, "
          f"avg scored {sweep_summary['avg_candidates']:.1f}")
    print(f"  Best random abstract sweep seed: {sweep_summary['best_seed']}")
    print(f"  Best random abstract sweep program: {program_text(sweep_summary['best_program'])}")

    print("\n========================================================================")
    print("  Step 5: Primitive priority-language upper bound")
    print("========================================================================")
    upper_bound = primitive_priority_upper_bound(DESCENT_TRAIN + DESCENT_HOLDOUT)
    upper_result = upper_bound["result"]
    canonical_count = count_canonical_forms()
    equivalence_ok = canonical_equivalence_smoke(DESCENT_TRAIN + DESCENT_HOLDOUT)
    print(f"  Distinct primitive priority policies: {upper_bound['distinct_policies']} "
          f"(canonical count <= 8 tokens: {canonical_count})")
    print(f"  Duplicate-rule canonicalization smoke test: {'pass' if equivalence_ok else 'fail'}")
    print(f"  Best primitive priority policy: {upper_result.solved}/{upper_result.total} solved")
    print(f"    {policy_text(upper_bound['policy'])}")

    print("\n========================================================================")
    print("  Step 6: Flat-preserving sequence-language headroom")
    print("========================================================================")
    sequence_diag = sequence_language_diagnostic()
    print(f"  Sequence source attempts: {len(sequence_diag['attempts'])}")
    print_symbols("sequence-contrastive", sequence_diag["contrastive_symbols"])
    print_symbols("sequence-passive", sequence_diag["passive_symbols"])
    seq_upper = sequence_diag["upper_bound"]
    seq_upper_result = seq_upper["result"]
    seq_random_sweep = summarize_sequence_random_sweep(sequence_diag["random_sweep"])
    suite_random_sweep = summarize_sequence_stress_suite_random_sweep(
        sequence_diag["random_stress_suite_sweep"],
    )
    train_selected_random_transfer = sequence_diag["train_selected_random_transfer"]
    posthoc_hard_suite = sequence_diag["posthoc_hard_suite"]
    long_suite_random_sweep = summarize_sequence_stress_suite_random_sweep(
        sequence_diag["long_random_stress_suite_sweep"],
    )
    binding_summary = summarize_sequence_binding_sensitivity(
        sequence_diag["binding_sensitivity"],
    )
    cross_motif_binding = summarize_sequence_cross_motif_binding(
        sequence_diag["cross_motif_binding"],
    )
    print(f"\n  Primitive sequence upper bound <= {seq_upper['max_len']} tokens: "
          f"{seq_upper_result.solved}/{seq_upper_result.total}, "
          f"{seq_upper['candidates_scored']} candidates")
    print(f"    {policy_text(seq_upper['policy'])}")
    print(f"\n  Sequence random-symbol sweep: {seq_random_sweep['count']} random seeds, "
          f"avg solved {seq_random_sweep['avg_solved']:.2f}/5, "
          f"range {seq_random_sweep['min_solved']}-{seq_random_sweep['max_solved']}/5, "
          f"avg symbol tok {seq_random_sweep['avg_symbol_tokens']:.2f}")
    print(f"  Best sequence random seed: {seq_random_sweep['best_seed']}")
    print(f"  Best sequence random search: {seq_random_sweep['best_candidates']} candidates, "
          f"{seq_random_sweep['best_symbol_tokens']} symbol tokens")
    print(f"  Best sequence random policy: {policy_text(seq_random_sweep['best_policy'])}")
    for case in sequence_diag["cases"]:
        print_case(case)
    print("\n  Sequence stress suite:")
    for row in sequence_diag["stress_suite"]:
        random_summary = row["random_summary"]
        total = row["contrastive"]["train"].total + row["contrastive"]["holdout"].total
        print(f"    {row['label']} len {len(row['path'])}: "
              f"no {case_solved(row['no_vocab'])}/{total}, "
              f"passive {case_solved(row['passive'])}/{total}, "
              f"contrastive {case_solved(row['contrastive'])}/{total}, "
              f"contrastive search {row['contrastive']['candidates_scored']} cand/"
              f"{row['contrastive']['symbol_tokens']} tok, "
              f"random avg {random_summary['avg_solved']:.2f}/{total}, "
              f"best {random_summary['max_solved']}/{total} "
              f"(seed {random_summary['best_seed']}, "
              f"{random_summary['best_candidates']} cand/"
              f"{random_summary['best_symbol_tokens']} tok)")
    print("\n  Same-vocabulary stress-suite random control:")
    print(f"    Contrastive suite: "
          f"{sequence_diag['contrastive_stress_suite']['total_solved']}/25 solved, "
          f"{sequence_diag['contrastive_stress_suite']['total_candidates']} candidates, "
          f"{sequence_diag['contrastive_stress_suite']['total_symbol_tokens']} symbol tokens")
    print(f"    Passive suite: "
          f"{sequence_diag['passive_stress_suite']['total_solved']}/25 solved, "
          f"{sequence_diag['passive_stress_suite']['total_candidates']} candidates, "
          f"{sequence_diag['passive_stress_suite']['total_symbol_tokens']} symbol tokens")
    print(f"    Random suite sweep: {suite_random_sweep['count']} same-vocabulary seeds, "
          f"avg solved {suite_random_sweep['avg_solved']:.2f}/25, "
          f"range {suite_random_sweep['min_solved']}-{suite_random_sweep['max_solved']}/25")
    print(f"    Best same-vocabulary random seed: {suite_random_sweep['best_seed']}, "
          f"{suite_random_sweep['best_candidates']} candidates, "
          f"{suite_random_sweep['best_symbol_tokens']} symbol tokens")
    print("    Train-selected random transfer:")
    print(f"      Contrastive split: train "
          f"{train_selected_random_transfer['contrastive_train_solved']}/"
          f"{train_selected_random_transfer['contrastive_train_total']}, "
          f"held-out motifs "
          f"{train_selected_random_transfer['contrastive_holdout_solved']}/"
          f"{train_selected_random_transfer['contrastive_holdout_total']}, "
          f"{train_selected_random_transfer['contrastive_train_symbol_tokens']}+"
          f"{train_selected_random_transfer['contrastive_holdout_symbol_tokens']} tokens")
    print(f"      Selected random seed {train_selected_random_transfer['selected_seed']}: "
          f"train {train_selected_random_transfer['selected_train_solved']}/"
          f"{train_selected_random_transfer['selected_train_total']}, "
          f"held-out motifs {train_selected_random_transfer['selected_holdout_solved']}/"
          f"{train_selected_random_transfer['selected_holdout_total']}, "
          f"{train_selected_random_transfer['selected_train_symbol_tokens']}+"
          f"{train_selected_random_transfer['selected_holdout_symbol_tokens']} tokens")
    print(f"      Random train ties: {train_selected_random_transfer['train_tie_count']}/"
          f"{train_selected_random_transfer['count']}; "
          f"full train+heldout transfer: "
          f"{train_selected_random_transfer['full_transfer_count']}/"
          f"{train_selected_random_transfer['count']}; "
          f"avg held-out solved "
          f"{train_selected_random_transfer['avg_holdout_solved']:.2f}/"
          f"{train_selected_random_transfer['selected_holdout_total']}")
    print(f"      Top train-tied random details: "
          f"{'; '.join(train_selected_random_transfer['train_tie_details'])}")
    print("    Post-hoc hard held-out motif probe:")
    print(f"      Motifs: {', '.join(posthoc_hard_suite['motifs'])}")
    print(f"      No vocabulary: {posthoc_hard_suite['no_vocab_solved']}/"
          f"{posthoc_hard_suite['total_possible']} solved, "
          f"{posthoc_hard_suite['no_vocab_symbol_tokens']} tokens")
    print(f"      Passive: {posthoc_hard_suite['passive_solved']}/"
          f"{posthoc_hard_suite['total_possible']} solved, "
          f"{posthoc_hard_suite['passive_symbol_tokens']} tokens")
    print(f"      Contrastive: {posthoc_hard_suite['contrastive_solved']}/"
          f"{posthoc_hard_suite['total_possible']} solved, "
          f"{posthoc_hard_suite['contrastive_symbol_tokens']} tokens, "
          f"{posthoc_hard_suite['contrastive_candidates']} candidates")
    print(f"      Train-selected random seed {posthoc_hard_suite['selected_random_seed']}: "
          f"{posthoc_hard_suite['selected_random_solved']}/"
          f"{posthoc_hard_suite['total_possible']} solved, "
          f"{posthoc_hard_suite['selected_random_symbol_tokens']} tokens, "
          f"{posthoc_hard_suite['selected_random_candidates']} candidates")
    print(f"      Random hard-suite sweep: {posthoc_hard_suite['random_count']} seeds, "
          f"avg {posthoc_hard_suite['random_avg_solved']:.2f}/"
          f"{posthoc_hard_suite['total_possible']}, "
          f"range {posthoc_hard_suite['random_min_solved']}-"
          f"{posthoc_hard_suite['random_max_solved']}/"
          f"{posthoc_hard_suite['total_possible']}, "
          f"best seed {posthoc_hard_suite['random_best_seed']} "
          f"with {posthoc_hard_suite['random_best_symbol_tokens']} tokens")
    print(f"    Matched long-random sweep: {long_suite_random_sweep['count']} same-vocabulary seeds, "
          f"avg solved {long_suite_random_sweep['avg_solved']:.2f}/25, "
          f"range {long_suite_random_sweep['min_solved']}-{long_suite_random_sweep['max_solved']}/25")
    print(f"    Best matched long-random seed: {long_suite_random_sweep['best_seed']}, "
          f"{long_suite_random_sweep['best_candidates']} candidates, "
          f"{long_suite_random_sweep['best_symbol_tokens']} symbol tokens")
    print("\n  Role-binding sensitivity:")
    print(f"    Pair-role mappings tested: {binding_summary['count']}")
    print(f"    Hand-defined mapping {role_order_text(HAND_DEFINED_DESCENT_ROLE_ORDER)}: "
          f"{binding_summary['hand_defined_solved']}/25 solved, "
          f"{binding_summary['hand_defined_candidates']} candidates, "
          f"{binding_summary['hand_defined_symbol_tokens']} symbol tokens")
    print(f"    Best mapping {role_order_text(binding_summary['best_role_order'])}: "
          f"{binding_summary['best_solved']}/25 solved, "
          f"{binding_summary['best_candidates']} candidates, "
          f"{binding_summary['best_symbol_tokens']} symbol tokens")
    print(f"    Train-selected mapping {role_order_text(binding_summary['train_selected_role_order'])}: "
          f"train {binding_summary['train_selected_train_solved']}/"
          f"{binding_summary['train_selected_train_total']}, "
          f"holdout {binding_summary['train_selected_holdout_solved']}/"
          f"{binding_summary['train_selected_holdout_total']}, "
          f"{binding_summary['train_selected_candidates']} candidates, "
          f"{binding_summary['train_selected_symbol_tokens']} symbol tokens")
    print(f"    Mappings tied for best solved count: {binding_summary['best_tie_count']}/"
          f"{binding_summary['count']}")
    print(f"      Best-solved tied mappings: "
          f"{'; '.join(binding_summary['best_tie_details'])}")
    print(f"    Mappings tied on train-selected solved count: {binding_summary['train_tie_count']}/"
          f"{binding_summary['count']}")
    print(f"      Train-tied mappings: "
          f"{'; '.join(binding_summary['train_tie_details'])}")
    print(f"    Mappings better than hand-defined on solved/tokens/candidates: "
          f"{binding_summary['better_than_hand']}/{binding_summary['count']}")
    if binding_summary["better_than_hand_details"]:
        print(f"      Better-than-hand mappings: "
              f"{'; '.join(binding_summary['better_than_hand_details'])}")
    print("\n  Cross-motif binding transfer:")
    print(f"    Train motifs: {', '.join(cross_motif_binding['train_motifs'])}")
    print(f"    Holdout motifs: {', '.join(cross_motif_binding['holdout_motifs'])}")
    print(f"    Hand-defined mapping {role_order_text(cross_motif_binding['hand_defined_role_order'])}: "
          f"train {cross_motif_binding['hand_defined_train_solved']}/"
          f"{cross_motif_binding['hand_defined_train_total']}, "
          f"holdout {cross_motif_binding['hand_defined_holdout_solved']}/"
          f"{cross_motif_binding['hand_defined_holdout_total']}")
    print(f"    Train-selected mapping {role_order_text(cross_motif_binding['train_selected_role_order'])}: "
          f"train {cross_motif_binding['train_selected_train_solved']}/"
          f"{cross_motif_binding['train_selected_train_total']}, "
          f"holdout {cross_motif_binding['train_selected_holdout_solved']}/"
          f"{cross_motif_binding['train_selected_holdout_total']}, "
          f"{cross_motif_binding['train_tie_count']}/"
          f"{cross_motif_binding['count']} mappings tied on train solved count")
    print(f"      Cross-motif train-tied mappings: "
          f"{'; '.join(cross_motif_binding['train_tie_details'])}")
    print("\n  Contrastive symbol-budget sensitivity:")
    for row in sequence_diag["symbol_budget"]:
        suite = row["suite"]
        print(f"    max {row['max_symbols']} symbols -> "
              f"{suite['total_solved']}/25 solved, "
              f"{suite['total_candidates']} candidates, "
              f"{suite['total_symbol_tokens']} symbol tokens")
    print("\n  Sequence miner ablations:")
    for row in sequence_diag["miner_ablations"]:
        suite = row["suite"]
        print(f"    {row['label']}: "
              f"{suite['total_solved']}/25 solved, "
              f"{suite['total_candidates']} candidates, "
              f"{suite['total_symbol_tokens']} symbol tokens")

    print("\n========================================================================")
    print("  Final report")
    print("========================================================================")
    totals = {
        case["label"]: case["train"].solved + case["holdout"].solved
        for case in cases
    }
    total_possible = cases[0]["train"].total + cases[0]["holdout"].total
    aggregate_by_label = {row["label"]: row for row in aggregate}
    primary_label = "Contrastive abstract symbols flat-preserving executor"
    primary = next(case for case in cases if case["label"] == primary_label)
    primary_avg = aggregate_by_label[primary_label]["avg_solved"]
    flat_baseline_labels = [
        "No vocabulary",
        "Same search without learned symbols",
        "Passive observation-only symbols",
        "Random reusable macros",
        "Random abstract symbols flat-preserving executor",
    ]
    best_flat_baseline_avg = max(
        aggregate_by_label[label]["avg_solved"]
        for label in flat_baseline_labels
    )
    best_flat_baseline_label = max(
        flat_baseline_labels,
        key=lambda label: aggregate_by_label[label]["avg_solved"],
    )
    triggered_contrastive_avg = aggregate_by_label["Contrastive abstract-trigger symbols"]["avg_solved"]
    random_sweep_avg = sweep_summary["avg_solved"]
    sequence_cases = {case["label"]: case for case in sequence_diag["cases"]}
    sequence_contrastive = sequence_cases["Sequence contrastive symbols"]
    sequence_no_vocab = sequence_cases["Sequence no vocabulary"]
    sequence_random = sequence_cases["Sequence random symbols"]
    sequence_total_possible = (
        sequence_contrastive["train"].total + sequence_contrastive["holdout"].total
    )
    sequence_stress_rows = sequence_diag["stress_suite"]
    stress_count = len(sequence_stress_rows)
    stress_contrastive_full = sum(
        case_solved(row["contrastive"]) == sequence_total_possible
        for row in sequence_stress_rows
    )
    stress_passive_full = sum(
        case_solved(row["passive"]) == sequence_total_possible
        for row in sequence_stress_rows
    )
    stress_random_best_full = sum(
        row["random_summary"]["max_solved"] == sequence_total_possible
        for row in sequence_stress_rows
    )
    stress_contrastive_candidate_wins = sum(
        case_solved(row["contrastive"]) >= row["random_summary"]["max_solved"]
        and row["contrastive"]["candidates_scored"] < row["random_summary"]["best_candidates"]
        for row in sequence_stress_rows
    )
    stress_contrastive_token_wins_or_ties = sum(
        case_solved(row["contrastive"]) >= row["random_summary"]["max_solved"]
        and row["contrastive"]["symbol_tokens"] <= row["random_summary"]["best_symbol_tokens"]
        for row in sequence_stress_rows
    )
    stress_random_avg = sum(
        row["random_summary"]["avg_solved"]
        for row in sequence_stress_rows
    ) / max(1, stress_count)
    suite_contrastive = sequence_diag["contrastive_stress_suite"]
    suite_passive = sequence_diag["passive_stress_suite"]
    suite_total_possible = sequence_total_possible * stress_count
    suite_contrastive_candidate_win = (
        suite_contrastive["total_solved"] >= suite_random_sweep["max_solved"]
        and suite_contrastive["total_candidates"] < suite_random_sweep["best_candidates"]
    )
    suite_contrastive_token_win_or_tie = (
        suite_contrastive["total_solved"] >= suite_random_sweep["max_solved"]
        and suite_contrastive["total_symbol_tokens"] <= suite_random_sweep["best_symbol_tokens"]
    )
    long_suite_random_token_win_or_tie = (
        suite_contrastive["total_solved"] >= long_suite_random_sweep["max_solved"]
        and suite_contrastive["total_symbol_tokens"] <= long_suite_random_sweep["best_symbol_tokens"]
    )
    budget_rows = sequence_diag["symbol_budget"]

    print("\n  Metric summary:")
    for case in cases:
        solved = case["train"].solved + case["holdout"].solved
        print(f"    {case['label']}: {solved}/{total_possible} solved, "
              f"expanded {case['expanded_tokens']} tok, symbol {case['symbol_tokens']} tok, "
              f"{case['candidates_scored']} scored")

    print("\n  Primary thesis verdict: flat-preserving compression")
    print(f"    Primary case: {primary_label}")
    print(f"    Seed-42 solved: {totals[primary_label]}/{total_possible}")
    print(f"    Five-seed average: {primary_avg:.2f}/{total_possible}")
    print(f"    Best flat-semantics baseline: {best_flat_baseline_label} at "
          f"{best_flat_baseline_avg:.2f}/{total_possible}")
    print(f"    Primitive priority-language upper bound: "
          f"{upper_result.solved}/{upper_result.total} across "
          f"{upper_bound['distinct_policies']} distinct policies")
    if primary_avg > best_flat_baseline_avg:
        print("    Supports the flat-compression thesis in aggregate.")
    elif (
        primary_avg == best_flat_baseline_avg
        and primary["symbol_tokens"] < min(
            case["symbol_tokens"]
            for case in cases
            if case["label"] in flat_baseline_labels
        )
    ):
        print("    Supports only a compression tie: no solved-count gain over baselines.")
    else:
        print("    Does not support the flat-compression transfer claim.")
        print("    Contrastive flat-preserving symbols did not beat the solved-count baseline.")
        if upper_result.solved == totals["No vocabulary"]:
            print("    The full primitive priority-language search found no policy above the baseline.")

    print("\n  Subpolicy artifact check:")
    best_case = max(cases, key=lambda case: case["train"].solved + case["holdout"].solved)
    best_case_solved = best_case["train"].solved + best_case["holdout"].solved
    print(f"    Best seed-42 case: {best_case['label']} at {best_case_solved}/{total_possible}.")
    best_aggregate = max(aggregate, key=lambda row: row["avg_solved"])
    print(f"    Best aggregate case: {best_aggregate['label']} at "
          f"{best_aggregate['avg_solved']:.2f}/{total_possible}.")
    if random_sweep_avg > triggered_contrastive_avg:
        print(f"    Random abstract sweep beat triggered contrastive symbols: "
              f"{random_sweep_avg:.2f}/{total_possible} vs "
              f"{triggered_contrastive_avg:.2f}/{total_possible}.")
    always_on_row = aggregate_by_label.get("Always-on random macros")
    if always_on_row and "avg_flat_solved" in always_on_row:
        print(f"    Always-on context programs averaged {always_on_row['avg_solved']:.2f}/{total_possible}, "
              f"but their flat equivalents averaged {always_on_row['avg_flat_solved']:.2f}/{total_possible}.")
    random_abstract_row = aggregate_by_label.get("Random abstract-trigger macros")
    if random_abstract_row and "avg_flat_solved" in random_abstract_row:
        print(f"    Random abstract context programs averaged {random_abstract_row['avg_solved']:.2f}/{total_possible}, "
              f"while their flat equivalents averaged {random_abstract_row['avg_flat_solved']:.2f}/{total_possible}.")
    random_flat_executor_row = aggregate_by_label.get("Random abstract symbols flat-preserving executor")
    if random_abstract_row and random_flat_executor_row:
        print(f"    Random abstract symbols under flat-preserving execution averaged "
              f"{random_flat_executor_row['avg_solved']:.2f}/{total_possible}.")
    contrastive_always_on_row = aggregate_by_label.get("Contrastive abstract fragments always-on")
    if contrastive_always_on_row:
        print(f"    Triggered contrastive symbols averaged {triggered_contrastive_avg:.2f}/{total_possible}; "
              f"the same fragments as always-on subpolicies averaged "
              f"{contrastive_always_on_row['avg_solved']:.2f}/{total_possible}.")
    random_abstract_always_on_row = aggregate_by_label.get("Random abstract fragments always-on")
    if random_abstract_row and random_abstract_always_on_row:
        print(f"    Random abstract triggers averaged {random_abstract_row['avg_solved']:.2f}/{total_possible}; "
              f"the same random fragments as always-on subpolicies averaged "
              f"{random_abstract_always_on_row['avg_solved']:.2f}/{total_possible}.")

    print("\n  Sequence-language headroom check:")
    print(f"    No vocabulary sequence search: {case_solved(sequence_no_vocab)}/{sequence_total_possible}.")
    print(f"    Random sequence symbols: {case_solved(sequence_random)}/{sequence_total_possible}.")
    print(f"    Random sequence sweep: {seq_random_sweep['avg_solved']:.2f}/{sequence_total_possible} "
          f"avg, range {seq_random_sweep['min_solved']}-{seq_random_sweep['max_solved']}.")
    print(f"    Contrastive sequence symbols: {case_solved(sequence_contrastive)}/{sequence_total_possible}.")
    print(f"    Primitive sequence upper bound <= {seq_upper['max_len']} tokens: "
          f"{seq_upper_result.solved}/{seq_upper_result.total}.")
    if case_solved(sequence_contrastive) > case_solved(sequence_no_vocab):
        print("    Sequence semantics creates flat-preserving headroom for compressed symbols.")
    if seq_random_sweep["avg_solved"] >= case_solved(sequence_contrastive):
        print("    The current sequence suite does not distinguish contrastive symbols from random symbols.")
    else:
        print("    Contrastive sequence symbols beat the average random-symbol sweep.")
    print(f"    Stress motifs solved by contrastive: {stress_contrastive_full}/{stress_count}.")
    print(f"    Stress motifs solved by passive: {stress_passive_full}/{stress_count}.")
    print(f"    Stress motifs where best random tied full solve: {stress_random_best_full}/{stress_count}.")
    print(f"    Stress motifs where contrastive tied solved count and used fewer candidates "
          f"than best random: {stress_contrastive_candidate_wins}/{stress_count}.")
    print(f"    Stress motifs where contrastive tied solved count and used no more symbol tokens "
          f"than best random: {stress_contrastive_token_wins_or_ties}/{stress_count}.")
    print(f"    Stress random sweep average across motifs: {stress_random_avg:.2f}/{sequence_total_possible}.")
    print(f"    Same-vocabulary stress suite contrastive: "
          f"{suite_contrastive['total_solved']}/{suite_total_possible}, "
          f"{suite_contrastive['total_candidates']} candidates, "
          f"{suite_contrastive['total_symbol_tokens']} symbol tokens.")
    print(f"    Same-vocabulary stress suite passive: "
          f"{suite_passive['total_solved']}/{suite_total_possible}.")
    print(f"    Same-vocabulary random sweep: {suite_random_sweep['avg_solved']:.2f}/{suite_total_possible} "
          f"avg, range {suite_random_sweep['min_solved']}-{suite_random_sweep['max_solved']}.")
    print(f"    Same-vocabulary best random: {suite_random_sweep['max_solved']}/{suite_total_possible}, "
          f"{suite_random_sweep['best_candidates']} candidates, "
          f"{suite_random_sweep['best_symbol_tokens']} symbol tokens.")
    print(f"    Train-selected random transfer: seed "
          f"{train_selected_random_transfer['selected_seed']}, "
          f"train {train_selected_random_transfer['selected_train_solved']}/"
          f"{train_selected_random_transfer['selected_train_total']}, "
          f"held-out motifs {train_selected_random_transfer['selected_holdout_solved']}/"
          f"{train_selected_random_transfer['selected_holdout_total']}, "
          f"{train_selected_random_transfer['selected_train_symbol_tokens']}+"
          f"{train_selected_random_transfer['selected_holdout_symbol_tokens']} tokens.")
    print(f"    Contrastive on same train/held-out split: "
          f"train {train_selected_random_transfer['contrastive_train_solved']}/"
          f"{train_selected_random_transfer['contrastive_train_total']}, "
          f"held-out motifs {train_selected_random_transfer['contrastive_holdout_solved']}/"
          f"{train_selected_random_transfer['contrastive_holdout_total']}, "
          f"{train_selected_random_transfer['contrastive_train_symbol_tokens']}+"
          f"{train_selected_random_transfer['contrastive_holdout_symbol_tokens']} tokens.")
    print(f"    Random vocabularies with full train+held-out transfer: "
          f"{train_selected_random_transfer['full_transfer_count']}/"
          f"{train_selected_random_transfer['count']}; "
          f"train-tied random vocabularies: "
          f"{train_selected_random_transfer['train_tie_count']}/"
          f"{train_selected_random_transfer['count']}.")
    print(f"    Post-hoc hard motif probe contrastive: "
          f"{posthoc_hard_suite['contrastive_solved']}/"
          f"{posthoc_hard_suite['total_possible']}, "
          f"{posthoc_hard_suite['contrastive_symbol_tokens']} tokens.")
    print(f"    Post-hoc hard motif train-selected random: "
          f"{posthoc_hard_suite['selected_random_solved']}/"
          f"{posthoc_hard_suite['total_possible']}, "
          f"{posthoc_hard_suite['selected_random_symbol_tokens']} tokens.")
    print(f"    Post-hoc hard motif random sweep: "
          f"{posthoc_hard_suite['random_avg_solved']:.2f}/"
          f"{posthoc_hard_suite['total_possible']} avg, "
          f"range {posthoc_hard_suite['random_min_solved']}-"
          f"{posthoc_hard_suite['random_max_solved']}, "
          f"best seed {posthoc_hard_suite['random_best_seed']} "
          f"with {posthoc_hard_suite['random_best_symbol_tokens']} tokens.")
    print(f"    Matched long-random sweep: {long_suite_random_sweep['avg_solved']:.2f}/{suite_total_possible} "
          f"avg, range {long_suite_random_sweep['min_solved']}-{long_suite_random_sweep['max_solved']}.")
    print(f"    Matched long-random best: {long_suite_random_sweep['max_solved']}/{suite_total_possible}, "
          f"{long_suite_random_sweep['best_candidates']} candidates, "
          f"{long_suite_random_sweep['best_symbol_tokens']} symbol tokens.")
    print(f"    Binding sensitivity hand-defined mapping: "
          f"{binding_summary['hand_defined_solved']}/{suite_total_possible}, "
          f"{binding_summary['hand_defined_candidates']} candidates, "
          f"{binding_summary['hand_defined_symbol_tokens']} symbol tokens.")
    print(f"    Binding sensitivity best mapping: "
          f"{binding_summary['best_solved']}/{suite_total_possible}, "
          f"{binding_summary['best_candidates']} candidates, "
          f"{binding_summary['best_symbol_tokens']} symbol tokens, "
          f"{binding_summary['best_tie_count']}/{binding_summary['count']} mappings tied by solved count.")
    print(f"    Best-solved tied mappings: "
          f"{'; '.join(binding_summary['best_tie_details'])}.")
    print(f"    Binding selected on train only: "
          f"{role_order_text(binding_summary['train_selected_role_order'])}, "
          f"train {binding_summary['train_selected_train_solved']}/"
          f"{binding_summary['train_selected_train_total']}, "
          f"holdout {binding_summary['train_selected_holdout_solved']}/"
          f"{binding_summary['train_selected_holdout_total']}, "
          f"{binding_summary['train_tie_count']}/{binding_summary['count']} mappings tied on train solved count.")
    print(f"    Train-tied mappings: "
          f"{'; '.join(binding_summary['train_tie_details'])}.")
    print(f"    Cross-motif binding selected on {','.join(cross_motif_binding['train_motifs'])}: "
          f"{role_order_text(cross_motif_binding['train_selected_role_order'])}, "
          f"train {cross_motif_binding['train_selected_train_solved']}/"
          f"{cross_motif_binding['train_selected_train_total']}, "
          f"held-out motifs {cross_motif_binding['train_selected_holdout_solved']}/"
          f"{cross_motif_binding['train_selected_holdout_total']}, "
          f"{cross_motif_binding['train_tie_count']}/{cross_motif_binding['count']} mappings tied on train solved count.")
    print(f"    Cross-motif train-tied mappings: "
          f"{'; '.join(cross_motif_binding['train_tie_details'])}.")
    if binding_summary["best_role_order"] == HAND_DEFINED_DESCENT_ROLE_ORDER:
        print("    The hand-defined role mapping is the best binding under this diagnostic.")
    elif binding_summary["hand_defined_solved"] == binding_summary["best_solved"]:
        print("    The hand-defined role mapping ties solved count but is not the most compressed binding.")
    else:
        print("    The hand-defined role mapping is not the best solved-count binding.")
    if binding_summary["train_selected_role_order"] == HAND_DEFINED_DESCENT_ROLE_ORDER:
        print("    Train-only binding selection chooses the hand-defined mapping.")
    else:
        print("    Train-only binding selection chooses a different mapping than the hand-defined one.")
    if suite_contrastive_candidate_win:
        print("    Contrastive ties same-vocabulary best random on solved count and uses fewer candidates.")
    if not suite_contrastive_token_win_or_tie:
        print("    Same-vocabulary best random still uses fewer symbol tokens than contrastive.")
    if (
        train_selected_random_transfer["selected_train_solved"]
        == train_selected_random_transfer["contrastive_train_solved"]
        and train_selected_random_transfer["selected_holdout_solved"]
        == train_selected_random_transfer["contrastive_holdout_solved"]
    ):
        print("    Train-selected random vocabulary also transfers fully on the held-out motifs.")
    if (
        train_selected_random_transfer["selected_train_symbol_tokens"]
        + train_selected_random_transfer["selected_holdout_symbol_tokens"]
        < train_selected_random_transfer["contrastive_train_symbol_tokens"]
        + train_selected_random_transfer["contrastive_holdout_symbol_tokens"]
    ):
        print("    Train-selected random uses fewer split-suite symbol tokens than contrastive.")
    if posthoc_hard_suite["contrastive_solved"] > posthoc_hard_suite["selected_random_solved"]:
        print("    Post-hoc hard motifs separate contrastive from the train-selected random seed.")
    if posthoc_hard_suite["random_max_solved"] >= posthoc_hard_suite["contrastive_solved"]:
        print("    Best random on the post-hoc hard motif sweep still reaches the contrastive solved count.")
    if not long_suite_random_token_win_or_tie:
        print("    A matched long-random vocabulary still finds a lower-token full solve.")
    for row in budget_rows:
        suite = row["suite"]
        print(f"    Contrastive max-symbol budget {row['max_symbols']}: "
              f"{suite['total_solved']}/{suite_total_possible}, "
              f"{suite['total_candidates']} candidates, "
              f"{suite['total_symbol_tokens']} symbol tokens.")
    for row in sequence_diag["miner_ablations"]:
        suite = row["suite"]
        print(f"    Miner ablation {row['label']}: "
              f"{suite['total_solved']}/{suite_total_possible}, "
              f"{suite['total_candidates']} candidates, "
              f"{suite['total_symbol_tokens']} symbol tokens.")

    print("\n  What is still missing:")
    print("    - Remove the hand-defined role slots between Grid and Descent.")
    print("    - Add millions-scale or at least many-seed attempt generation.")
    print("    - Improve contrastive mining under flat-preserving sequence semantics.")
    print("    - Make sequence targets beat best-of-random on solved count, not only search effort.")
    print("    - If subpolicy learning is pursued separately, define it as a different thesis.")
    print("    - Add stronger held-out domains where the same role mapping is not obvious.")
    print()


if __name__ == "__main__":
    main()

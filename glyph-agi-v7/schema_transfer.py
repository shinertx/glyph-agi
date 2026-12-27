#!/usr/bin/env python3
"""GlyphCode v7.1: goal-free relational schema transfer.

Source and target use disjoint primitive roles. Only equality structure can
transfer; exact source chunks are included as controls and should fail.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import permutations
import math
import random
from statistics import mean
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import main as exact_mdl


Role = int
Vector = Tuple[int, ...]
Fragment = Tuple[Role, ...]
Pattern = Tuple[int, ...]

ROLE_COUNT = 12
SOURCE_ROLES = tuple(range(0, 6))
TARGET_ROLES = tuple(range(6, 12))
SLOT_COUNT = 4
SCHEMA_TEMPLATES: Tuple[Pattern, ...] = (
    (0, 1, 2, 3, 2, 1, 0),
    (0, 1, 0, 2, 3, 2, 0),
    (0, 1, 2, 0, 3, 1, 2),
    (0, 1, 2, 3, 0, 2, 1, 3),
)
SCHEMA_LENGTHS = tuple(sorted(set(map(len, SCHEMA_TEMPLATES))))
SOURCE_TRACE_COUNT = 240
SCHEMA_COUNT = len(SCHEMA_TEMPLATES)
CALIBRATION_TASK_COUNT = 8
HOLDOUT_TASK_COUNT = 16
SEARCH_DEPTH = 6
SEARCH_BEAM_WIDTH = 64
PASS_FRACTION = 0.80

SOURCE_NAMES = tuple(f"quill-{i:02d}" for i in range(ROLE_COUNT))
TARGET_NAMES = tuple(f"stone-{i:02d}" for i in range(ROLE_COUNT))


def one_hot(index: int) -> Vector:
    return tuple(int(position == index) for position in range(ROLE_COUNT))


ROLE_SIGNATURES: Tuple[Vector, ...] = tuple(sorted(one_hot(i) for i in range(ROLE_COUNT)))


def add(left: Vector, right: Vector) -> Vector:
    return tuple(a + b for a, b in zip(left, right))


def subtract(left: Vector, right: Vector) -> Vector:
    return tuple(a - b for a, b in zip(left, right))


@dataclass(frozen=True)
class Transition:
    before: Vector
    action: str
    after: Vector


@dataclass(frozen=True)
class Domain:
    name: str
    action_signatures: Tuple[Tuple[str, Vector], ...]

    @property
    def actions(self) -> Tuple[str, ...]:
        return tuple(action for action, _ in self.action_signatures)

    def signature(self, action: str) -> Vector:
        return dict(self.action_signatures)[action]

    def action_for_role(self, role: Role) -> str:
        signature = ROLE_SIGNATURES[role]
        return next(action for action, effect in self.action_signatures if effect == signature)

    def act(self, state: Vector, action: str) -> Vector:
        return add(state, self.signature(action))


@dataclass(frozen=True)
class Binding:
    source_action_to_role: Mapping[str, Role]
    target_action_to_role: Mapping[str, Role]
    target_role_to_action: Mapping[Role, str]
    accuracy: float


def make_domain(name: str, names: Sequence[str], seed: int) -> Domain:
    rng = random.Random(seed)
    shuffled = list(names)
    rng.shuffle(shuffled)
    return Domain(name, tuple(sorted(zip(shuffled, ROLE_SIGNATURES))))


def probe(domain: Domain) -> Dict[str, Vector]:
    origin = (0,) * ROLE_COUNT
    return {
        action: subtract(domain.act(origin, action), origin)
        for action in domain.actions
    }


def infer_binding(source: Domain, target: Domain) -> Binding:
    source_effects = probe(source)
    target_effects = probe(target)
    ordered = tuple(sorted(source_effects.values()))
    if len(set(ordered)) != ROLE_COUNT or set(ordered) != set(target_effects.values()):
        raise ValueError("domains do not have a unique shared dynamics structure")
    effect_to_role = {effect: index for index, effect in enumerate(ordered)}
    source_map = {action: effect_to_role[effect] for action, effect in source_effects.items()}
    target_map = {action: effect_to_role[effect] for action, effect in target_effects.items()}
    inverse = {role: action for action, role in target_map.items()}
    expected = {action: ROLE_SIGNATURES.index(effect) for action, effect in target_effects.items()}
    correct = sum(target_map[action] == role for action, role in expected.items())
    return Binding(source_map, target_map, inverse, correct / ROLE_COUNT)


def canonical_pattern(fragment: Sequence[Role]) -> Pattern:
    mapping: Dict[Role, int] = {}
    result = []
    for role in fragment:
        if role not in mapping:
            mapping[role] = len(mapping)
        result.append(mapping[role])
    return tuple(result)


def instantiate(pattern: Pattern, binding: Sequence[Role]) -> Fragment:
    if len(binding) != max(pattern) + 1:
        raise ValueError("schema binding has the wrong arity")
    return tuple(binding[slot] for slot in pattern)


def random_instance(pattern: Pattern, roles: Sequence[Role], rng: random.Random) -> Fragment:
    binding = rng.sample(list(roles), max(pattern) + 1)
    return instantiate(pattern, binding)


def trace_from_roles(domain: Domain, roles: Sequence[Role]) -> Tuple[Transition, ...]:
    state = (0,) * ROLE_COUNT
    trace = []
    for role in roles:
        action = domain.action_for_role(role)
        after = domain.act(state, action)
        trace.append(Transition(state, action, after))
        state = after
    return tuple(trace)


def generate_source_traces(domain: Domain, seed: int) -> Tuple[Tuple[Transition, ...], ...]:
    rng = random.Random(seed)
    traces = []
    for trace_index in range(SOURCE_TRACE_COUNT):
        schema_ids = [trace_index % SCHEMA_COUNT]
        schema_ids.extend(rng.randrange(SCHEMA_COUNT) for _ in range(rng.randint(3, 7)))
        roles = tuple(
            role
            for schema_id in schema_ids
            for role in random_instance(SCHEMA_TEMPLATES[schema_id], SOURCE_ROLES, rng)
        )
        traces.append(trace_from_roles(domain, roles))
    return tuple(traces)


def canonicalize_traces(
    traces: Sequence[Sequence[Transition]],
    action_to_role: Mapping[str, Role],
) -> Tuple[Fragment, ...]:
    result = []
    for trace in traces:
        roles = []
        for transition in trace:
            role = action_to_role[transition.action]
            if subtract(transition.after, transition.before) != ROLE_SIGNATURES[role]:
                raise ValueError("binding disagrees with observed dynamics")
            roles.append(role)
        result.append(tuple(roles))
    return tuple(result)


def windows(sequence: Sequence[Role], length: int) -> Iterable[Fragment]:
    for start in range(len(sequence) - length + 1):
        yield tuple(sequence[start:start + length])


def pattern_slots(pattern: Pattern) -> int:
    return max(pattern) + 1


def schema_match(fragment: Sequence[Role], pattern: Pattern) -> bool:
    return len(fragment) == len(pattern) and canonical_pattern(fragment) == pattern


def encoded_sequence_cost(sequence: Fragment, patterns: Sequence[Pattern]) -> int:
    costs = [0] + [10**9] * len(sequence)
    for end in range(1, len(sequence) + 1):
        costs[end] = min(costs[end], costs[end - 1] + 1)
        for pattern in patterns:
            start = end - len(pattern)
            if start >= 0 and schema_match(sequence[start:end], pattern):
                use_cost = 1 + pattern_slots(pattern)
                costs[end] = min(costs[end], costs[start] + use_cost)
    return costs[-1]


@dataclass(frozen=True)
class SchemaVocabulary:
    label: str
    patterns: Tuple[Pattern, ...] = tuple()
    exact_fragments: Tuple[Fragment, ...] = tuple()
    corpus_before: int = 0
    corpus_after: int = 0

    @property
    def saved_tokens(self) -> int:
        return self.corpus_before - self.corpus_after


def vocabulary_cost(sequences: Sequence[Fragment], patterns: Sequence[Pattern]) -> Tuple[int, int]:
    before = sum(map(len, sequences))
    dictionary = sum(len(pattern) + 1 for pattern in patterns)
    after = dictionary + sum(encoded_sequence_cost(sequence, patterns) for sequence in sequences)
    return before, after


def boundary_relation(fragment: Fragment, outside_role: Role | None) -> int:
    if outside_role is None:
        return -1
    binding = tuple(dict.fromkeys(fragment))
    try:
        return binding.index(outside_role)
    except ValueError:
        return -1


def entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if not total:
        return 0.0
    return -sum(
        (count / total) * math.log2(count / total)
        for count in counts.values()
    )


def schema_statistics(
    sequences: Sequence[Fragment],
) -> Tuple[Counter, Dict[Pattern, Counter]]:
    counts: Counter = Counter()
    boundaries: Dict[Pattern, Counter] = {}
    for sequence in sequences:
        for length in SCHEMA_LENGTHS:
            for start, fragment in enumerate(windows(sequence, length)):
                pattern = canonical_pattern(fragment)
                if pattern_slots(pattern) == SLOT_COUNT and len(set(pattern)) < len(pattern):
                    counts[pattern] += 1
                    left = sequence[start - 1] if start else None
                    right_index = start + length
                    right = sequence[right_index] if right_index < len(sequence) else None
                    relation = (
                        boundary_relation(fragment, left),
                        boundary_relation(fragment, right),
                    )
                    boundaries.setdefault(pattern, Counter())[relation] += 1
    return counts, boundaries


def learn_schemas(sequences: Sequence[Fragment], max_schemas: int = SCHEMA_COUNT) -> SchemaVocabulary:
    counts, _ = schema_statistics(sequences)

    ranked = []
    for pattern, count in counts.items():
        per_use_saving = len(pattern) - (1 + pattern_slots(pattern))
        gain = count * per_use_saving - (len(pattern) + 1)
        if gain > 0:
            ranked.append((gain, count, len(pattern), pattern))
    ranked.sort(reverse=True)
    patterns = tuple(row[-1] for row in ranked[:max_schemas])
    before, after = vocabulary_cost(sequences, patterns)
    return SchemaVocabulary("goal-free relational schemas", patterns, tuple(), before, after)


def learn_context_independent_schemas(
    sequences: Sequence[Fragment],
    max_schemas: int = SCHEMA_COUNT,
) -> SchemaVocabulary:
    """Prefer compression patterns whose boundaries vary independently."""
    counts, boundaries = schema_statistics(sequences)
    ranked = []
    for pattern, count in counts.items():
        per_use_saving = len(pattern) - (1 + pattern_slots(pattern))
        gain = count * per_use_saving - (len(pattern) + 1)
        boundary_entropy = entropy(boundaries[pattern])
        score = gain * boundary_entropy
        if gain > 0 and boundary_entropy > 0:
            ranked.append((score, gain, boundary_entropy, count, len(pattern), pattern))
    ranked.sort(reverse=True)
    patterns = tuple(row[-1] for row in ranked[:max_schemas])
    before, after = vocabulary_cost(sequences, patterns)
    return SchemaVocabulary(
        "context-independent relational schemas",
        patterns,
        tuple(),
        before,
        after,
    )


def _model_bits(patterns: Sequence[Pattern], max_schemas: int) -> float:
    bits = math.log2(max_schemas + 1)
    max_len = max(SCHEMA_LENGTHS)
    for pattern in patterns:
        bits += math.log2(max_len) + len(pattern) * math.log2(pattern_slots(pattern))
    return bits


def _encoded_sequence_bits(sequence: Fragment, patterns: Sequence[Pattern]) -> float:
    n_roles = len(SOURCE_ROLES)
    op_bits = math.log2(n_roles + len(patterns))
    use_bits = [op_bits + math.log2(math.perm(n_roles, pattern_slots(p))) for p in patterns]
    costs = [0.0] + [1e18] * len(sequence)
    for end in range(1, len(sequence) + 1):
        best = costs[end - 1] + op_bits
        for idx, pattern in enumerate(patterns):
            start = end - len(pattern)
            if start >= 0 and schema_match(sequence[start:end], pattern):
                cand = costs[start] + use_bits[idx]
                if cand < best:
                    best = cand
        costs[end] = best
    return costs[-1]


def _two_part_total_bits(
    sequences: Sequence[Fragment],
    patterns: Sequence[Pattern],
    max_schemas: int,
) -> float:
    return _model_bits(patterns, max_schemas) + sum(
        _encoded_sequence_bits(seq, patterns) for seq in sequences
    )


def learn_two_part_mdl_schemas(
    sequences: Sequence[Fragment],
    max_schemas: int = SCHEMA_COUNT,
) -> SchemaVocabulary:
    """Strict two-part MDL bit-length minimization L(H) + L(D | H) with no entropy prior."""
    counts, _ = schema_statistics(sequences)
    candidates_ranked = []
    for pattern, count in counts.items():
        per_use_saving = len(pattern) - (1 + pattern_slots(pattern))
        gain = count * per_use_saving - (len(pattern) + 1)
        if gain > 0:
            candidates_ranked.append((gain, count, len(pattern), pattern))
    candidates_ranked.sort(reverse=True)
    pool = [row[-1] for row in candidates_ranked[:40]]

    bits_before = _two_part_total_bits(sequences, (), max_schemas)
    chosen: List[Pattern] = []
    current_bits = bits_before

    while len(chosen) < max_schemas:
        best_pattern: Pattern | None = None
        best_bits = current_bits
        for cand in pool:
            if cand in chosen:
                continue
            trial = tuple(chosen) + (cand,)
            trial_bits = _two_part_total_bits(sequences, trial, max_schemas)
            if trial_bits < best_bits - 1e-6:
                best_bits = trial_bits
                best_pattern = cand
        if best_pattern is None:
            break
        chosen.append(best_pattern)
        current_bits = best_bits

    return SchemaVocabulary(
        "two-part MDL relational schemas",
        tuple(chosen),
        tuple(),
        round(bits_before),
        round(current_bits),
    )


def frequent_exact_vocabulary(sequences: Sequence[Fragment]) -> SchemaVocabulary:
    counts: Counter = Counter()
    for sequence in sequences:
        for length in SCHEMA_LENGTHS:
            counts.update(windows(sequence, length))
    fragments = tuple(fragment for fragment, _ in counts.most_common(SCHEMA_COUNT))
    before = sum(map(len, sequences))
    return SchemaVocabulary("exact n-gram frequency", tuple(), fragments, before, before)


def exact_mdl_vocabulary(sequences: Sequence[Fragment]) -> SchemaVocabulary:
    learned = exact_mdl.learn_mdl_vocabulary(sequences, max_symbols=SCHEMA_COUNT)
    return SchemaVocabulary(
        "standard exact MDL",
        tuple(),
        learned.expansions,
        learned.corpus_tokens_before,
        learned.corpus_tokens_after,
    )


def random_canonical_pattern(length: int, slots: int, rng: random.Random) -> Pattern:
    while True:
        raw = tuple(rng.randrange(slots) for _ in range(length))
        pattern = canonical_pattern(raw)
        if pattern_slots(pattern) == slots and len(set(pattern)) < len(pattern):
            return pattern


def matched_random_schemas(template: SchemaVocabulary, seed: int) -> SchemaVocabulary:
    rng = random.Random(seed)
    patterns = []
    seen = set()
    for learned in template.patterns:
        while True:
            pattern = random_canonical_pattern(len(learned), pattern_slots(learned), rng)
            if pattern not in seen:
                seen.add(pattern)
                patterns.append(pattern)
                break
    return SchemaVocabulary(f"matched random schemas {seed}", tuple(patterns))


def shuffled_schemas(template: SchemaVocabulary, seed: int) -> SchemaVocabulary:
    rng = random.Random(seed)
    forbidden = set(template.patterns)
    patterns = []
    for learned in template.patterns:
        positions = list(learned)
        for _ in range(1000):
            rng.shuffle(positions)
            candidate = canonical_pattern(positions)
            if candidate not in forbidden and candidate not in patterns:
                patterns.append(candidate)
                break
        else:
            raise RuntimeError("could not produce a distinct shuffled schema")
    return SchemaVocabulary("shuffled learned schemas", tuple(patterns))


def oracle_schemas() -> SchemaVocabulary:
    return SchemaVocabulary("oracle relational schemas", SCHEMA_TEMPLATES)


def empty_vocabulary() -> SchemaVocabulary:
    return SchemaVocabulary("no vocabulary")


def build_blocks(vocabulary: SchemaVocabulary) -> Tuple[Fragment, ...]:
    blocks = {(role,) for role in TARGET_ROLES}
    blocks.update(vocabulary.exact_fragments)
    for pattern in vocabulary.patterns:
        for binding in permutations(TARGET_ROLES, pattern_slots(pattern)):
            blocks.add(instantiate(pattern, binding))
    return tuple(sorted(blocks))


@dataclass(frozen=True)
class ProbeResult:
    progress: int
    solved: bool


@dataclass(frozen=True)
class Task:
    name: str
    required_actions: Tuple[str, ...]

    def evaluate(self, actions: Sequence[str]) -> ProbeResult:
        progress = 0
        for actual, required in zip(actions, self.required_actions):
            if actual != required:
                break
            progress += 1
        return ProbeResult(progress, tuple(actions) == self.required_actions)


def generate_tasks(
    domain: Domain,
    seed: int,
    count: int,
    motifs_per_task: int,
    forbidden: Sequence[Fragment],
    prefix: str,
) -> Tuple[Tuple[Task, ...], Tuple[Fragment, ...]]:
    rng = random.Random(seed)
    forbidden_set = set(forbidden)
    role_sequences = []
    seen = set()
    while len(role_sequences) < count:
        roles = tuple(
            role
            for _ in range(motifs_per_task)
            for role in random_instance(rng.choice(SCHEMA_TEMPLATES), TARGET_ROLES, rng)
        )
        if roles not in forbidden_set and roles not in seen:
            seen.add(roles)
            role_sequences.append(roles)
    tasks = tuple(
        Task(
            f"{prefix}-{index}",
            tuple(domain.action_for_role(role) for role in roles),
        )
        for index, roles in enumerate(role_sequences)
    )
    return tasks, tuple(role_sequences)


def maximum_exact_overlap(source: Sequence[Fragment], target: Sequence[Fragment]) -> int:
    source_fragments = set()
    max_possible = min(max(map(len, source)), max(map(len, target)))
    for sequence in source:
        for length in range(1, max_possible + 1):
            source_fragments.update(windows(sequence, length))
    for length in range(max_possible, 0, -1):
        if any(fragment in source_fragments for sequence in target for fragment in windows(sequence, length)):
            return length
    return 0


@dataclass(frozen=True)
class SearchResult:
    solved: bool
    program_tokens: int
    candidates: int


def search_task(
    evaluate: Callable[[Sequence[str]], ProbeResult],
    role_to_action: Mapping[Role, str],
    blocks: Sequence[Fragment],
) -> SearchResult:
    beam: Tuple[Fragment, ...] = (tuple(),)
    candidates_scored = 0
    for depth in range(1, SEARCH_DEPTH + 1):
        candidates = {prefix + block for prefix in beam for block in blocks}
        viable = []
        solved = []
        for candidate in sorted(candidates):
            actions = tuple(role_to_action[role] for role in candidate)
            result = evaluate(actions)
            candidates_scored += 1
            if result.solved:
                solved.append(candidate)
            elif result.progress == len(candidate):
                viable.append((result.progress, candidate))
        if solved:
            return SearchResult(True, depth, candidates_scored)
        viable.sort(key=lambda row: (-row[0], len(row[1]), row[1]))
        beam = tuple(candidate for _, candidate in viable[:SEARCH_BEAM_WIDTH])
        if not beam:
            break
    return SearchResult(False, SEARCH_DEPTH, candidates_scored)


@dataclass(frozen=True)
class SuiteResult:
    label: str
    solved: int
    total: int
    candidates: int
    solved_program_tokens: int


def evaluate_suite(tasks: Sequence[Task], binding: Binding, vocabulary: SchemaVocabulary) -> SuiteResult:
    blocks = build_blocks(vocabulary)
    rows = [search_task(task.evaluate, binding.target_role_to_action, blocks) for task in tasks]
    solved = [row for row in rows if row.solved]
    return SuiteResult(
        vocabulary.label,
        len(solved),
        len(tasks),
        sum(row.candidates for row in rows),
        sum(row.program_tokens for row in solved),
    )


def rank_suite(result: SuiteResult) -> Tuple[int, int, int, str]:
    return (-result.solved, result.solved_program_tokens, result.candidates, result.label)


@dataclass(frozen=True)
class RandomRow:
    seed: int
    calibration: SuiteResult
    holdout: SuiteResult


@dataclass(frozen=True)
class SeedResult:
    seed: int
    binding_accuracy: float
    overlap: int
    learned: SchemaVocabulary
    recovered_oracle_schemas: int
    no_vocabulary: SuiteResult
    exact_ngram: SuiteResult
    exact_mdl: SuiteResult
    shuffled: SuiteResult
    learned_result: SuiteResult
    selected_random: RandomRow
    random_average: float
    random_max: int
    random_full: int
    random_count: int
    oracle: SuiteResult
    passed: bool


def run_seed(seed: int, random_count: int, miner: str = "plain") -> SeedResult:
    source = make_domain("source", SOURCE_NAMES, 10_000 + seed)
    target = make_domain("target", TARGET_NAMES, 20_000 + seed)
    binding = infer_binding(source, target)
    raw = generate_source_traces(source, 30_000 + seed)
    source_sequences = canonicalize_traces(raw, binding.source_action_to_role)
    if miner == "context":
        learned = learn_context_independent_schemas(source_sequences)
    elif miner == "twopart-mdl":
        learned = learn_two_part_mdl_schemas(source_sequences)
    else:
        learned = learn_schemas(source_sequences)

    calibration_tasks, calibration_roles = generate_tasks(
        target, 40_000 + seed, CALIBRATION_TASK_COUNT, 3, source_sequences, "calibration"
    )
    holdout_tasks, holdout_roles = generate_tasks(
        target,
        50_000 + seed,
        HOLDOUT_TASK_COUNT,
        4,
        tuple(source_sequences) + tuple(calibration_roles),
        "holdout",
    )
    overlap = maximum_exact_overlap(source_sequences, tuple(calibration_roles) + tuple(holdout_roles))

    no_vocab = evaluate_suite(holdout_tasks, binding, empty_vocabulary())
    ngram_vocab = frequent_exact_vocabulary(source_sequences)
    mdl_vocab = exact_mdl_vocabulary(source_sequences)
    shuffled_vocab = shuffled_schemas(learned, 60_000 + seed)
    exact_ngram = evaluate_suite(holdout_tasks, binding, ngram_vocab)
    exact_mdl_result = evaluate_suite(holdout_tasks, binding, mdl_vocab)
    shuffled_result = evaluate_suite(holdout_tasks, binding, shuffled_vocab)
    oracle_result = evaluate_suite(holdout_tasks, binding, oracle_schemas())
    learned_result = evaluate_suite(holdout_tasks, binding, learned)

    random_rows = []
    for index in range(random_count):
        random_seed = 70_000 + seed * 10_000 + index
        vocabulary = matched_random_schemas(learned, random_seed)
        random_rows.append(RandomRow(
            random_seed,
            evaluate_suite(calibration_tasks, binding, vocabulary),
            evaluate_suite(holdout_tasks, binding, vocabulary),
        ))
    selected = min(random_rows, key=lambda row: rank_suite(row.calibration) + (row.seed,))
    random_solved = [row.holdout.solved for row in random_rows]
    random_max = max(random_solved)
    random_full = sum(value == HOLDOUT_TASK_COUNT for value in random_solved)
    recovered = sum(pattern in learned.patterns for pattern in SCHEMA_TEMPLATES)

    passed = all((
        set(source.actions).isdisjoint(target.actions),
        binding.accuracy == 1.0,
        overlap < 3,
        learned.saved_tokens > 0,
        oracle_result.solved == oracle_result.total,
        learned_result.solved >= math.ceil(0.80 * HOLDOUT_TASK_COUNT),
        learned_result.solved > no_vocab.solved,
        learned_result.solved > exact_ngram.solved,
        learned_result.solved > exact_mdl_result.solved,
        learned_result.solved > shuffled_result.solved,
        learned_result.solved > selected.holdout.solved,
        learned_result.solved > random_max,
    ))
    return SeedResult(
        seed,
        binding.accuracy,
        overlap,
        learned,
        recovered,
        no_vocab,
        exact_ngram,
        exact_mdl_result,
        shuffled_result,
        learned_result,
        selected,
        mean(random_solved),
        random_max,
        random_full,
        random_count,
        oracle_result,
        passed,
    )


def print_suite(label: str, row: SuiteResult) -> None:
    print(
        f"    {label}: {row.solved}/{row.total} solved, "
        f"{row.candidates} candidates, {row.solved_program_tokens} solved-program tokens"
    )


def run_experiment(
    seed_count: int,
    random_count: int,
    miner: str = "plain",
    seed_offset: int = 0,
) -> Tuple[SeedResult, ...]:
    print("GlyphCode v7.1 - goal-free relational schema transfer")
    print("=" * 72)
    print("Source roles: 0-5; target roles: 6-11; exact transfer forbidden")
    print(
        f"Protocol: miner={miner}, seeds {seed_offset}-{seed_offset + seed_count - 1}, "
        f"{random_count} matched random schema sets/seed"
    )
    print()
    rows = []
    for seed in range(seed_offset, seed_offset + seed_count):
        row = run_seed(seed, random_count, miner=miner)
        rows.append(row)
        print(f"Seed {seed}: {'PASS' if row.passed else 'FAIL'}")
        print(
            f"    binding {row.binding_accuracy:.0%}, max exact overlap {row.overlap}, "
            f"oracle schemas recovered {row.recovered_oracle_schemas}/{SCHEMA_COUNT}"
        )
        print(
            f"    schema MDL: {row.learned.corpus_before} -> {row.learned.corpus_after} "
            f"({row.learned.saved_tokens:+d}), patterns {row.learned.patterns}"
        )
        print_suite("no vocabulary", row.no_vocabulary)
        print_suite("exact n-gram", row.exact_ngram)
        print_suite("standard exact MDL", row.exact_mdl)
        print_suite("shuffled schemas", row.shuffled)
        print_suite("goal-free schemas", row.learned_result)
        print_suite(f"train-selected random {row.selected_random.seed}", row.selected_random.holdout)
        print(
            f"    random holdout: avg {row.random_average:.2f}/{HOLDOUT_TASK_COUNT}, "
            f"max {row.random_max}/{HOLDOUT_TASK_COUNT}, full {row.random_full}/{row.random_count}"
        )
        print_suite("oracle schemas", row.oracle)
        print()

    passed = sum(row.passed for row in rows)
    required = math.ceil(PASS_FRACTION * seed_count)
    print("Aggregate verdict")
    print("=" * 72)
    print(f"Seeds passing: {passed}/{seed_count}; required {required}/{seed_count}")
    print(f"Mean random maximum: {mean(row.random_max for row in rows):.2f}/{HOLDOUT_TASK_COUNT}")
    if passed >= required:
        print("NARROW RELATIONAL-SCHEMA CLAIM SUPPORTED under this synthetic benchmark.")
    else:
        print("NARROW RELATIONAL-SCHEMA CLAIM NOT SUPPORTED under the fixed rule.")
    print("What is still missing:")
    print("  - Schemas richer than equality patterns.")
    print("  - Autonomous slot binding rather than downstream enumeration.")
    print("  - Non-identical and noisy cross-domain dynamics.")
    print("  - Branching, state, memory, and terminal-only task feedback.")
    return tuple(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--random-schemas", type=int, default=50)
    parser.add_argument("--miner", choices=("plain", "context", "twopart-mdl"), default="plain")
    parser.add_argument("--seed-offset", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seeds < 1 or args.random_schemas < 1:
        raise SystemExit("counts must be positive")
    run_experiment(
        args.seeds,
        args.random_schemas,
        miner=args.miner,
        seed_offset=args.seed_offset,
    )


if __name__ == "__main__":
    main()

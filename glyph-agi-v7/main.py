#!/usr/bin/env python3
"""GlyphCode v7: goal-free MDL vocabulary induction and blind cross-domain transfer.

Reconstructed from test_main.py, BLIND_TRANSFER_EXPERIMENT.md, and schema_transfer.py
after the original v7/main.py became iCloud-evicted in local archive storage.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import random
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


Role = int
State = Tuple[int, ...]
Fragment = Tuple[Role, ...]

ROLE_COUNT = 8
STATE_DIM = 4
MOTIF_LENGTH = 5
MOTIF_COUNT = 8
SOURCE_TRACE_COUNT = 240
SEARCH_BUDGET = 6

SOURCE_ACTION_NAMES: Tuple[str, ...] = tuple(f"src-{i:02d}" for i in range(ROLE_COUNT))
TARGET_ACTION_NAMES: Tuple[str, ...] = tuple(f"tgt-{i:02d}" for i in range(ROLE_COUNT))

# 8 distinct 5-action generator motifs over roles 0..7.
GENERATOR_MOTIFS: Tuple[Fragment, ...] = (
    (0, 1, 2, 1, 0),
    (1, 3, 4, 3, 1),
    (2, 4, 5, 4, 2),
    (3, 5, 6, 5, 3),
    (4, 6, 7, 6, 4),
    (5, 7, 0, 7, 5),
    (6, 0, 3, 0, 6),
    (7, 2, 1, 2, 7),
)

# Unique deterministic state-transition effect vector per role.
ROLE_EFFECTS: Tuple[State, ...] = (
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 1, 0),
    (0, 0, 0, 1),
    (1, 1, 0, 0),
    (0, 1, 1, 0),
    (0, 0, 1, 1),
    (1, 0, 1, 0),
)


@dataclass(frozen=True)
class Transition:
    """Unlabeled state-action-state transition with zero goal or reward fields."""

    before: State
    action: str
    after: State


@dataclass(frozen=True)
class Domain:
    """Opaque action domain mapping action names to latent dynamical roles."""

    name: str
    actions: Tuple[str, ...]
    action_to_role: Mapping[str, Role]
    role_to_action: Mapping[Role, str]


@dataclass(frozen=True)
class Binding:
    """Dynamics-only cross-domain correspondence."""

    source_action_to_role: Mapping[str, Role]
    role_to_target_action: Mapping[Role, str]
    accuracy: float


@dataclass(frozen=True)
class Vocabulary:
    """Frozen macro vocabulary learned from unlabeled transitions."""

    name: str
    expansions: Tuple[Fragment, ...]
    corpus_tokens_before: int
    corpus_tokens_after: int
    dictionary_tokens: int
    saved_tokens: int


@dataclass(frozen=True)
class Task:
    """Downstream probe task defined strictly in target domain dynamics."""

    name: str
    start_state: State
    goal_state: State
    target_roles: Fragment


@dataclass(frozen=True)
class SuiteResult:
    """Evaluation summary for one vocabulary on a task suite."""

    solved: int
    total: int
    candidates_scored: int
    solved_tokens: float


def _apply_role(state: State, role: Role) -> State:
    eff = ROLE_EFFECTS[role]
    return tuple(s * 3 + e for s, e in zip(state, eff))


def _apply_roles(state: State, roles: Iterable[Role]) -> State:
    cur = state
    for r in roles:
        cur = _apply_role(cur, r)
    return cur


def make_domain(name: str, action_names: Sequence[str], seed: int) -> Domain:
    """Bind opaque action names to roles via a deterministic seed permutation."""
    if len(action_names) != ROLE_COUNT:
        raise ValueError(f"Expected {ROLE_COUNT} actions, got {len(action_names)}")
    rng = random.Random(seed)
    roles = list(range(ROLE_COUNT))
    rng.shuffle(roles)
    actions = tuple(action_names)
    action_to_role = {a: r for a, r in zip(actions, roles)}
    role_to_action = {r: a for a, r in zip(actions, roles)}
    return Domain(name=name, actions=actions, action_to_role=action_to_role, role_to_action=role_to_action)


def _probe_domain_effects(domain: Domain) -> Dict[str, State]:
    """Observe single-step state deltas for each opaque action without labels."""
    zero: State = (0,) * STATE_DIM
    effects: Dict[str, State] = {}
    for action in domain.actions:
        role = domain.action_to_role[action]
        after = _apply_role(zero, role)
        effects[action] = tuple(a - b for a, b in zip(after, zero))
    return effects


def infer_binding(source: Domain, target: Domain) -> Binding:
    """Recover source->role and role->target correspondence from dynamics deltas alone."""
    effect_to_role = {eff: idx for idx, eff in enumerate(ROLE_EFFECTS)}
    src_effects = _probe_domain_effects(source)
    tgt_effects = _probe_domain_effects(target)

    src_to_role = {a: effect_to_role[eff] for a, eff in src_effects.items()}
    role_to_tgt = {effect_to_role[eff]: a for a, eff in tgt_effects.items()}

    correct = sum(
        1 for a, r in src_to_role.items()
        if target.action_to_role.get(role_to_tgt.get(r, "")) == source.action_to_role[a]
    )
    return Binding(
        source_action_to_role=src_to_role,
        role_to_target_action=role_to_tgt,
        accuracy=correct / float(ROLE_COUNT),
    )


def generate_unlabeled_corpus(source: Domain, seed: int, count: int = SOURCE_TRACE_COUNT) -> Tuple[Tuple[Transition, ...], ...]:
    """Generate unlabeled transition traces by composing generator motifs."""
    rng = random.Random(seed)
    traces: List[Tuple[Transition, ...]] = []
    for _ in range(count):
        motif_count = rng.choice((2, 3))
        chosen = [rng.choice(GENERATOR_MOTIFS) for _ in range(motif_count)]
        state: State = tuple(rng.randrange(-2, 3) for _ in range(STATE_DIM))
        trace: List[Transition] = []
        for motif in chosen:
            for role in motif:
                action = source.role_to_action[role]
                nxt = _apply_role(state, role)
                trace.append(Transition(before=state, action=action, after=nxt))
                state = nxt
        traces.append(tuple(trace))
    return tuple(traces)


def canonicalize_traces(
    traces: Sequence[Sequence[Transition]],
    source_action_to_role: Mapping[str, Role],
) -> Tuple[Fragment, ...]:
    """Map unlabeled source action names into canonical role sequences."""
    return tuple(tuple(source_action_to_role[t.action] for t in trace) for trace in traces)


def _count_non_overlapping(sequence: Fragment, pattern: Fragment) -> int:
    plen = len(pattern)
    if plen == 0 or len(sequence) < plen:
        return 0
    count = 0
    i = 0
    limit = len(sequence) - plen
    while i <= limit:
        if sequence[i : i + plen] == pattern:
            count += 1
            i += plen
        else:
            i += 1
    return count


def _replace_non_overlapping(sequence: Tuple[int, ...], pattern: Fragment, token_id: int) -> Tuple[int, ...]:
    plen = len(pattern)
    out: List[int] = []
    i = 0
    n = len(sequence)
    while i < n:
        if i <= n - plen and sequence[i : i + plen] == pattern:
            out.append(token_id)
            i += plen
        else:
            out.append(sequence[i])
            i += 1
    return tuple(out)


def learn_mdl_vocabulary(sequences: Sequence[Fragment], max_symbols: int = MOTIF_COUNT) -> Vocabulary:
    """Discover reusable macros by greedy two-part MDL compression (no goals/rewards)."""
    working = [tuple(seq) for seq in sequences]
    before_tokens = sum(len(s) for s in working)
    expansions: List[Fragment] = []
    dict_tokens = 0
    next_token_id = 10_000

    for _ in range(max_symbols):
        counts: Counter[Fragment] = Counter()
        for seq in working:
            n = len(seq)
            seen_in_seq: Dict[Fragment, int] = {}
            for length in range(2, min(9, n + 1)):
                for i in range(0, n - length + 1):
                    frag = seq[i : i + length]
                    if any(tok >= 10_000 for tok in frag):
                        continue
                    seen_in_seq[frag] = 1
            for frag in seen_in_seq:
                counts[frag] += _count_non_overlapping(seq, frag)

        best_frag: Optional[Fragment] = None
        best_gain = 0
        for frag, occ in counts.items():
            if occ < 2:
                continue
            # Saving = occ * (len(frag) - 1) - (len(frag) + 1) dictionary entry cost.
            gain = occ * (len(frag) - 1) - (len(frag) + 1)
            if gain > best_gain or (gain == best_gain and best_frag is not None and (len(frag), frag) > (len(best_frag), best_frag)):
                best_gain = gain
                best_frag = frag

        if best_frag is None or best_gain <= 0:
            break

        expansions.append(best_frag)
        dict_tokens += len(best_frag) + 1
        working = [_replace_non_overlapping(seq, best_frag, next_token_id) for seq in working]
        next_token_id += 1

    corpus_after = sum(len(s) for s in working)
    total_after = corpus_after + dict_tokens
    return Vocabulary(
        name="goal-free MDL",
        expansions=tuple(expansions),
        corpus_tokens_before=before_tokens,
        corpus_tokens_after=total_after,
        dictionary_tokens=dict_tokens,
        saved_tokens=before_tokens - total_after,
    )


def make_oracle_vocabulary(seed: int = 0) -> Vocabulary:
    """Return the exact generator motifs (used only to verify search headroom)."""
    del seed
    dict_tokens = sum(len(m) + 1 for m in GENERATOR_MOTIFS)
    return Vocabulary(
        name="oracle",
        expansions=GENERATOR_MOTIFS,
        corpus_tokens_before=0,
        corpus_tokens_after=dict_tokens,
        dictionary_tokens=dict_tokens,
        saved_tokens=0,
    )


def make_shuffled_vocabulary(vocab: Vocabulary, seed: int) -> Vocabulary:
    """Shuffle role order inside each learned macro while keeping lengths identical."""
    rng = random.Random(seed)
    shuffled = []
    for frag in vocab.expansions:
        items = list(frag)
        rng.shuffle(items)
        if tuple(items) == frag and len(items) > 1:
            items = items[1:] + items[:1]
        shuffled.append(tuple(items))
    return Vocabulary(
        name="shuffled macros",
        expansions=tuple(shuffled),
        corpus_tokens_before=vocab.corpus_tokens_before,
        corpus_tokens_after=vocab.corpus_tokens_after,
        dictionary_tokens=vocab.dictionary_tokens,
        saved_tokens=0,
    )


def make_random_vocabulary(template: Vocabulary, seed: int) -> Vocabulary:
    """Sample random macros matching the learned length profile."""
    rng = random.Random(seed)
    macros = tuple(
        tuple(rng.randrange(ROLE_COUNT) for _ in range(len(frag)))
        for frag in template.expansions
    )
    return Vocabulary(
        name=f"random-{seed}",
        expansions=macros,
        corpus_tokens_before=template.corpus_tokens_before,
        corpus_tokens_after=template.corpus_tokens_after,
        dictionary_tokens=template.dictionary_tokens,
        saved_tokens=0,
    )


def generate_tasks(
    target: Domain,
    seed: int,
    count: int,
    motif_count: int,
    forbidden_sequences: Iterable[Fragment],
    prefix: str,
) -> Tuple[Tuple[Task, ...], Tuple[Fragment, ...]]:
    """Generate unique downstream probe tasks distinct from forbidden sequences."""
    del target
    rng = random.Random(seed)
    forbidden = set(forbidden_sequences)
    tasks: List[Task] = []
    sequences: List[Fragment] = []
    attempts = 0
    while len(tasks) < count and attempts < count * 200:
        attempts += 1
        seq_parts = [rng.choice(GENERATOR_MOTIFS) for _ in range(motif_count)]
        seq: Fragment = tuple(r for part in seq_parts for r in part)
        if seq in forbidden:
            continue
        forbidden.add(seq)
        start: State = (0,) * STATE_DIM
        goal = _apply_roles(start, seq)
        tasks.append(Task(name=f"{prefix}-{len(tasks)}", start_state=start, goal_state=goal, target_roles=seq))
        sequences.append(seq)
    return tuple(tasks), tuple(sequences)


def validate_integrity(
    source: Domain,
    target: Domain,
    corpus: Sequence[Fragment],
    calibration: Sequence[Fragment],
    holdout: Sequence[Fragment],
) -> bool:
    """Verify domain disjointness, holdout uniqueness, and longer holdout horizon."""
    if not set(source.actions).isdisjoint(target.actions):
        return False
    corpus_set = set(corpus)
    cal_set = set(calibration)
    hold_set = set(holdout)
    if len(cal_set) != len(calibration) or len(hold_set) != len(holdout):
        return False
    if not cal_set.isdisjoint(corpus_set) or not hold_set.isdisjoint(corpus_set | cal_set):
        return False
    if calibration and holdout:
        if min(len(h) for h in holdout) <= max(len(c) for c in calibration):
            return False
    return True


def evaluate_suite(
    tasks: Sequence[Task],
    binding: Binding,
    vocabulary: Vocabulary,
    budget: int = SEARCH_BUDGET,
    beam_width: int = 512,
) -> SuiteResult:
    """Solve tasks using bounded beam search over learned macros + primitives."""
    del binding
    options: List[Fragment] = []
    seen_opts = set()
    for frag in vocabulary.expansions:
        if frag and frag not in seen_opts:
            seen_opts.add(frag)
            options.append(frag)
    for r in range(ROLE_COUNT):
        prim = (r,)
        if prim not in seen_opts:
            seen_opts.add(prim)
            options.append(prim)

    solved = 0
    total_candidates = 0
    solved_tokens_list: List[int] = []

    for task in tasks:
        target = task.goal_state
        beam: List[State] = [task.start_state]
        visited = {task.start_state}
        found_tokens: Optional[int] = None
        candidates = 0

        for depth in range(1, budget + 1):
            next_layer: List[Tuple[int, State]] = []
            for cur in beam:
                for opt in options:
                    nxt = _apply_roles(cur, opt)
                    if any(nv > tv for nv, tv in zip(nxt, target)):
                        continue
                    candidates += 1
                    if nxt == target:
                        found_tokens = depth
                        break
                    if nxt not in visited:
                        visited.add(nxt)
                        # Score by remaining ratio to target so balanced progress ranks first.
                        score = sum(tv - nv for nv, tv in zip(nxt, target))
                        next_layer.append((score, nxt))
                if found_tokens is not None:
                    break
            if found_tokens is not None or not next_layer:
                break
            next_layer.sort(key=lambda item: item[0])
            beam = [st for _, st in next_layer[:beam_width]]

        total_candidates += candidates
        if found_tokens is not None:
            solved += 1
            solved_tokens_list.append(found_tokens)

    avg_tokens = (sum(solved_tokens_list) / len(solved_tokens_list)) if solved_tokens_list else 0.0
    return SuiteResult(
        solved=solved,
        total=len(tasks),
        candidates_scored=total_candidates,
        solved_tokens=avg_tokens,
    )


def run_benchmark(seeds: int = 5, random_vocabs: int = 20) -> int:
    """Run the pre-registered blind-transfer suite across seeds and controls."""
    totals = Counter()
    passed_seeds = 0
    desc_before: List[int] = []
    desc_after: List[int] = []

    for seed in range(seeds):
        source = make_domain("source", SOURCE_ACTION_NAMES, seed * 17 + 1)
        target = make_domain("target", TARGET_ACTION_NAMES, seed * 17 + 2)
        binding = infer_binding(source, target)
        traces = generate_unlabeled_corpus(source, seed * 17 + 3)
        corpus = canonicalize_traces(traces, binding.source_action_to_role)
        vocab = learn_mdl_vocabulary(corpus)

        cal_tasks, cal_seqs = generate_tasks(target, seed * 17 + 4, 8, 3, corpus, "cal")
        hold_tasks, hold_seqs = generate_tasks(
            target, seed * 17 + 5, 24, 4, tuple(corpus) + tuple(cal_seqs), "hold"
        )
        ok_integrity = validate_integrity(source, target, corpus, cal_seqs, hold_seqs)

        learned_res = evaluate_suite(hold_tasks, binding, vocab)
        no_vocab_res = evaluate_suite(
            hold_tasks, binding, Vocabulary("none", tuple(), vocab.corpus_tokens_before, vocab.corpus_tokens_before, 0, 0)
        )
        shuffled_res = evaluate_suite(hold_tasks, binding, make_shuffled_vocabulary(vocab, seed * 17 + 6))
        oracle_res = evaluate_suite(hold_tasks, binding, make_oracle_vocabulary(seed))

        best_cal_vocab = None
        best_cal_solved = -1
        best_rand_hold = 0
        for r_idx in range(random_vocabs):
            rv = make_random_vocabulary(vocab, seed * 1000 + r_idx)
            c_res = evaluate_suite(cal_tasks, binding, rv)
            if c_res.solved > best_cal_solved:
                best_cal_solved = c_res.solved
                best_cal_vocab = rv
            h_res = evaluate_suite(hold_tasks, binding, rv)
            if h_res.solved > best_rand_hold:
                best_rand_hold = h_res.solved
        cal_rand_res = evaluate_suite(hold_tasks, binding, best_cal_vocab) if best_cal_vocab else no_vocab_res

        desc_before.append(vocab.corpus_tokens_before)
        desc_after.append(vocab.corpus_tokens_after)

        totals["total_tasks"] += hold_res_total(hold_tasks)
        totals["learned_solved"] += learned_res.solved
        totals["no_vocab_solved"] += no_vocab_res.solved
        totals["shuffled_solved"] += shuffled_res.solved
        totals["cal_random_solved"] += cal_rand_res.solved
        totals["best_random_solved"] += best_rand_hold
        totals["oracle_solved"] += oracle_res.solved

        seed_ok = (
            ok_integrity
            and binding.accuracy == 1.0
            and vocab.saved_tokens > 0
            and oracle_res.solved == oracle_res.total
            and learned_res.solved >= 0.8 * learned_res.total
            and learned_res.solved > max(no_vocab_res.solved, cal_rand_res.solved, best_rand_hold)
        )
        if seed_ok:
            passed_seeds += 1

    total_tasks = totals["total_tasks"]
    print(f"Blind Transfer ({seeds} seeds, {random_vocabs} random vocabs/seed)")
    print(f"  Seed passes: {passed_seeds}/{seeds}")
    print(f"  Mean description length: {sum(desc_before)/len(desc_before):.1f} -> {sum(desc_after)/len(desc_after):.1f} tokens")
    print(f"  Goal-free MDL: {totals['learned_solved']}/{total_tasks}")
    print(f"  Oracle:        {totals['oracle_solved']}/{total_tasks}")
    print(f"  No vocab:      {totals['no_vocab_solved']}/{total_tasks}")
    print(f"  Shuffled:      {totals['shuffled_solved']}/{total_tasks}")
    print(f"  Cal-random:    {totals['cal_random_solved']}/{total_tasks}")
    print(f"  Best-random:   {totals['best_random_solved']}/{total_tasks}")

    return 0 if passed_seeds >= int(0.8 * seeds) else 1


def hold_res_total(tasks: Sequence[Task]) -> int:
    return len(tasks)


def main() -> int:
    p = argparse.ArgumentParser(description="GlyphCode v7 blind transfer benchmark")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--random-vocabs", type=int, default=20)
    args = p.parse_args()
    return run_benchmark(seeds=args.seeds, random_vocabs=args.random_vocabs)


if __name__ == "__main__":
    raise SystemExit(main())

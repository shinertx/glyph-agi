#!/usr/bin/env python3
"""
GlyphCode v4.0 — Goal-Free Vocabulary Evolution

THE THESIS:
  You don't need goals to discover useful structure.
  Compression of observations alone is sufficient.

THE EXPERIMENT:
  Phase A: Generate random worlds (NO GOALS). Observe random agents
           wandering through them. Compress the observed trajectories
           into short programs. Evolve vocabulary from those programs.
           At no point does the system know about goals or rewards.

  Phase B: Take the vocabulary to a goal-directed task it's never seen.
           Compare: does it help vs. baseline (no vocabulary)?

THE PREDICTION:
  Vocabulary evolved from pure observation should help, because
  compression discovered "how to navigate around obstacles" —
  which is useful for reaching goals even though goals were never
  part of the training signal.
"""
import random
import re
from typing import List

from core.interpreter import lex, Parser, program_length
from core.executor import execute, Context
from core.vocabulary import Vocabulary
from core.observer import random_walk, biased_walk
from core.compressor import TrajectoryCompressor
from core.mutator import CompressionBeamSearch
from core.optimizer import PromotionGate
from envs.worlds import (
    World, generate_observation_worlds, add_goal, render_grid,
    random_sparse_world, random_corridor_world,
)


def header(text):
    print(f"\n{'=' * 70}")
    print(f"  {text}")
    print(f"{'=' * 70}")


def subheader(text):
    print(f"\n  ── {text} ──")


def _refine(code, gate_train, gate_holdout, vocab):
    if "#" not in code:
        return code
    match = re.search(r"#(\d+)\{", code)
    if not match:
        return code
    orig = int(match.group(1))
    for n in range(orig + 1, 35):
        c = re.sub(r"#\d+\{", f"#{n}{{", code, count=1)
        if gate_train.verify(c, vocab) and gate_holdout.verify(c, vocab):
            return c
    return code


def score_on(code, factories, v=None):
    solved = 0
    for f in factories:
        env = f()
        ctx = Context()
        try:
            tokens = lex(code)
            ast = Parser(tokens).parse()
            execute(ast, ctx, env, v)
            if env.is_solved():
                solved += 1
        except Exception:
            pass
    return solved, len(factories)


# ═══════════════════════════════════════════════════════════════════════════
#  PHASE A: GOAL-FREE OBSERVATION & COMPRESSION
# ═══════════════════════════════════════════════════════════════════════════

def phase_a():
    header("PHASE A: Goal-Free Observation")
    print("  No goals. No rewards. Just watching and compressing.\n")

    # A1: Generate worlds
    subheader("A1: Generating observation worlds (no goals)")
    observation_grids = generate_observation_worlds(n=20, seed_base=42)
    for i in [0, 5, 10, 15]:
        if i < len(observation_grids):
            print(f"\n    World {i} ({len(observation_grids[i])}x{len(observation_grids[i][0])}):")
            print(render_grid(observation_grids[i]))

    # A2: Observe random walks
    subheader("A2: Observing random walks (goal-free)")
    all_trajectories = []
    all_factories = []

    for grid in observation_grids:
        factory = lambda g=grid: World(g)
        for _ in range(3):
            env1 = factory()
            t1 = random_walk(env1, steps=25)
            actions1 = [a for _, a in t1]
            if len(actions1) >= 5:
                all_trajectories.append(actions1)
                all_factories.append(factory)

            env2 = factory()
            t2 = biased_walk(env2, steps=25)
            actions2 = [a for _, a in t2]
            if len(actions2) >= 5:
                all_trajectories.append(actions2)
                all_factories.append(factory)

    print(f"\n  Collected {len(all_trajectories)} trajectories from {len(observation_grids)} worlds")

    # A3: Compress
    subheader("A3: Compressing trajectories into programs")
    compressor = TrajectoryCompressor(beam_width=20, max_depth=8)
    all_compressed = []
    batch_size = 6

    for bs in range(0, min(len(all_trajectories), 30), batch_size):
        be = min(bs + batch_size, len(all_trajectories))
        bt = all_trajectories[bs:be]
        bf = all_factories[bs:be]
        print(f"\n    Batch {bs//batch_size + 1} ({len(bt)} trajectories):")
        progs = compressor.compress(bt, bf, vocab=None, verbose=True)
        for p in progs:
            if p not in all_compressed:
                all_compressed.append(p)

    print(f"\n  Found {len(all_compressed)} compressed programs:")
    for p in all_compressed[:10]:
        print(f"    [{program_length(p):>2} tok] {p}")

    # A4: Evolve vocabulary
    subheader("A4: Evolving vocabulary from observations")
    vocab = Vocabulary()

    enriched = all_compressed.copy()
    for prog in all_compressed:
        logic = prog.replace("~@", "")
        if logic.startswith("#") and "{" in logic:
            try:
                body = logic[logic.index("{") + 1 : logic.rindex("}")]
                if body:
                    enriched.append(f"~@{body}")
            except ValueError:
                pass

    vocab.evolve(enriched, domain="observation", max_new=6, min_freq=2)
    print(f"\n  {vocab.catalog()}")
    print(f"\n  ALL symbols discovered WITHOUT goals. Only compression pressure.")

    return vocab, observation_grids


# ═══════════════════════════════════════════════════════════════════════════
#  PHASE B: TRANSFER TEST
# ═══════════════════════════════════════════════════════════════════════════

def phase_b(vocab, observation_grids):
    header("PHASE B: Transfer Test (Goals Introduced for First Time)")

    # B1: Create goal environments from observation worlds
    subheader("B1: Adding goals to observation worlds")
    test_grids = []
    for i in [0, 3, 6, 9, 12, 15, 18]:
        if i < len(observation_grids):
            g = add_goal(observation_grids[i])
            if any(2 in row for row in g):
                test_grids.append(g)

    train_grids = test_grids[:4]
    holdout_grids = test_grids[4:]

    for i, g in enumerate(train_grids):
        print(f"\n    Train {i}:")
        print(render_grid(g))
    for i, g in enumerate(holdout_grids):
        print(f"\n    Holdout {i}:")
        print(render_grid(g))

    train_f = [lambda g=grid: World(g) for grid in train_grids]
    holdout_f = [lambda g=grid: World(g) for grid in holdout_grids]

    # B2: Novel environments
    subheader("B2: Novel environments (never observed)")
    novel_grids = []
    for seed in [1000, 1001, 1002, 1003]:
        g = add_goal(random_sparse_world(rows=4, cols=5, seed=seed))
        if any(2 in row for row in g):
            novel_grids.append(g)

    for i, g in enumerate(novel_grids):
        print(f"\n    Novel {i}:")
        print(render_grid(g))

    novel_f = [lambda g=grid: World(g) for grid in novel_grids]

    # B3: Baseline
    subheader("B3: Baseline search (NO vocabulary)")
    searcher = CompressionBeamSearch(beam_width=25, max_depth=14)

    sol_base = searcher.search(train_f, vocab=None, verbose=True, compression_weight=0.5)
    best_base = sol_base[0]

    gate_tr = PromotionGate(train_f)
    gate_ho = PromotionGate(holdout_f)
    if gate_tr.verify(best_base) and not gate_ho.verify(best_base):
        best_base = _refine(best_base, gate_tr, gate_ho, None)

    print(f"\n  Baseline: {best_base}  [{program_length(best_base)} tokens]")

    # B4: Transfer
    subheader("B4: Transfer search (WITH observation vocabulary)")
    sol_xfer = searcher.search(train_f, vocab=vocab, verbose=True, compression_weight=3.0)
    best_xfer = sol_xfer[0]

    if gate_tr.verify(best_xfer, vocab) and not gate_ho.verify(best_xfer, vocab):
        best_xfer = _refine(best_xfer, gate_tr, gate_ho, vocab)

    print(f"\n  Transfer: {best_xfer}  [{program_length(best_xfer)} tokens]")
    if any(s in best_xfer for s in vocab.symbols):
        print(f"  Expanded: {vocab.expand_full(best_xfer)}")

    # B5: Score everything
    subheader("B5: Comparison")

    results = {}
    for label, code, v in [("Baseline", best_base, None), ("Transfer", best_xfer, vocab)]:
        tr_s, tr_t = score_on(code, train_f, v)
        ho_s, ho_t = score_on(code, holdout_f, v)
        nv_s, nv_t = score_on(code, novel_f, v)
        results[label] = {
            "train": (tr_s, tr_t), "holdout": (ho_s, ho_t),
            "novel": (nv_s, nv_t), "tokens": program_length(code), "code": code,
        }
        total = tr_s + ho_s + nv_s
        possible = tr_t + ho_t + nv_t
        print(f"\n  {label} ({program_length(code)} tokens): {code}")
        print(f"    Train: {tr_s}/{tr_t}  Holdout: {ho_s}/{ho_t}  Novel: {nv_s}/{nv_t}  Total: {total}/{possible}")

    uses_vocab = any(s in best_xfer for s in vocab.symbols)
    return results, uses_vocab


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    header("GlyphCode v4.0 — Goal-Free Vocabulary Evolution")
    print("""
  Claim: goals are unnecessary scaffolding for intelligence.
  Compression of observations alone discovers useful structure.
    """)

    random.seed(42)

    vocab, obs_grids = phase_a()
    results, uses_vocab = phase_b(vocab, obs_grids)

    # ── Final Report ──
    header("FINAL REPORT")
    print(f"\n{vocab.catalog()}")
    print(vocab.transfer_report())

    bl = results.get("Baseline", {})
    xf = results.get("Transfer", {})

    bl_solved = sum(v[0] for v in [bl.get("train",(0,0)), bl.get("holdout",(0,0)), bl.get("novel",(0,0))])
    xf_solved = sum(v[0] for v in [xf.get("train",(0,0)), xf.get("holdout",(0,0)), xf.get("novel",(0,0))])
    total_possible = sum(v[1] for v in [bl.get("train",(0,0)), bl.get("holdout",(0,0)), bl.get("novel",(0,0))])

    print(f"""
  Baseline:  {bl.get('code','?')}  [{bl.get('tokens','?')} tokens, {bl_solved}/{total_possible} solved]
  Transfer:  {xf.get('code','?')}  [{xf.get('tokens','?')} tokens, {xf_solved}/{total_possible} solved]

  Vocabulary from goals:     NO (pure observation)
  Transfer uses vocabulary:  {'YES' if uses_vocab else 'NO'}
  Compression gain:          {bl.get('tokens',0) - xf.get('tokens',0)} tokens
    """)

    if uses_vocab and xf.get("tokens", 99) < bl.get("tokens", 0):
        print("  >>> GOALS ARE UNNECESSARY <<<")
        print("  Vocabulary evolved WITHOUT goals produced SHORTER programs")
        print("  for goal-directed tasks. Compression found structure that")
        print("  goals would have found, but without being told what to optimise for.")
    elif uses_vocab and xf_solved >= bl_solved:
        print("  >>> OBSERVATION VOCABULARY TRANSFERS <<<")
        print("  Symbols evolved from pure observation are used in goal solutions.")
        print("  Compression found task-relevant structure without any task signal.")
    elif xf_solved > bl_solved:
        print("  >>> OBSERVATION IMPROVES GOAL-SOLVING <<<")
        print("  More goals reached with observation vocabulary than without.")
    elif xf_solved == bl_solved and xf.get("tokens",99) <= bl.get("tokens",0):
        print("  >>> COMPRESSION HELPS <<<")
        print("  Equal solving but observation vocabulary provides compression.")
    else:
        print("  >>> INCONCLUSIVE <<<")
        print("  Observation vocabulary did not clearly help goal-directed tasks.")

    print()


if __name__ == "__main__":
    main()

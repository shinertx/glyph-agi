"""GlyphCode v8.1: Cross-Law Physics Transfer (Drag + 3-Body Perturbation).

Learns and freezes the 2-body schema on pure Source World A (zero drag,
zero perturber), then tests whether it transfers to World B instances that
have quadratic atmospheric drag AND a second gravitational body under a
tight 40-try budget.
"""
from __future__ import annotations

import argparse
import math
import random
from typing import List, Tuple

from blind_physics import (
    BlindBinding,
    CompressedManeuverSchema,
    _random_schema,
    _solve_no_vocab,
    infer_blind_binding,
    learn_compressed_schema,
)
from physics_env import BlindPhysicsWorld, TransferOutcome


def _solve_adapted_4d(
    world: BlindPhysicsWorld,
    schema: CompressedManeuverSchema,
    binding: BlindBinding,
    budget: int,
) -> Tuple[TransferOutcome, TransferOutcome, int]:
    """Run zero-shot try #1 from frozen 2-body schema, then 4D residual refinement (including angle1)."""
    rho = world.r_target / binding.r_start_hat
    dv1_n, ang_n, coast_n, dv2_n = schema.predict_normalized(rho)

    v_scale = math.sqrt(binding.mu_hat / binding.r_start_hat)
    t_scale = math.sqrt((binding.r_start_hat ** 3) / binding.mu_hat)

    cur = [dv1_n * v_scale, ang_n, coast_n * t_scale, dv2_n * v_scale]
    zero_shot = world.evaluate(binding.encode(*cur))
    best_out = zero_shot
    tries_to_solve = 1 if best_out.solved else budget + 1

    # Full 4D residual refinement (including angle1 to counter 3-body & drag asymmetry)
    step_sizes = [0.05 * v_scale, 0.12, 0.25 * t_scale, 0.05 * v_scale]
    scale_idx = 0

    while world.eval_count < budget and scale_idx < 3:
        improved = False
        for c_pos in range(4):
            for direction in (-1.0, 1.0):
                if world.eval_count >= budget:
                    break
                trial = cur[:]
                trial[c_pos] += direction * step_sizes[c_pos] * (0.5 ** scale_idx)
                if c_pos == 2 and trial[c_pos] < 0.05:
                    continue
                out = world.evaluate(binding.encode(*trial))
                if out.solved and tries_to_solve > budget:
                    tries_to_solve = world.eval_count
                if out.score > best_out.score:
                    best_out = out
                    cur = trial
                    improved = True
        if not improved:
            scale_idx += 1

    return zero_shot, best_out, tries_to_solve


def run_benchmark(seeds: int = 10, budget: int = 40, random_schemas: int = 20) -> int:
    schema = learn_compressed_schema(seed=0)
    print(
        f"World A Pure 2-Body Schema: raw={schema.raw_bits:.0f}b -> "
        f"compressed={schema.compressed_bits:.1f}b ({schema.compression_ratio:.2f}x)"
    )

    test_ratios = (1.55, 1.95, 2.45, 2.95)
    total_tasks = seeds * len(test_ratios)

    zero_shot_solved = 0
    adapted_solved = 0
    novocab_solved = 0
    shuffled_solved = 0

    adapted_tries: List[int] = []
    zero_shot_scores: List[float] = []
    adapted_scores: List[float] = []
    novocab_scores: List[float] = []
    shuffled_scores: List[float] = []
    seed_passes = 0

    for s in range(seeds):
        rng = random.Random(2000 + s)
        mu_b = rng.uniform(0.6, 2.5)
        r_start_b = rng.uniform(0.8, 1.8)
        drag_b = rng.uniform(0.008, 0.022)
        perturber_b = (
            mu_b * rng.uniform(0.06, 0.14),
            r_start_b * rng.uniform(-3.2, -2.2),
            r_start_b * rng.uniform(1.5, 2.8),
        )
        p = [0, 1, 2, 3]
        rng.shuffle(p)
        signs = (rng.choice((-1, 1)), rng.choice((-1, 1)), 1, rng.choice((-1, 1)))

        seed_ok = 0
        for t_idx, rho in enumerate(test_ratios):
            r_target_b = r_start_b * rho

            w_glyph = BlindPhysicsWorld(
                r_start_b, r_target_b, mu_b,
                perm=p, signs=signs, drag=drag_b, perturber=perturber_b,
            )
            binding = infer_blind_binding(w_glyph)
            zs_out, ad_out, ad_try = _solve_adapted_4d(w_glyph, schema, binding, budget=budget)
            zero_shot_scores.append(zs_out.score)
            adapted_scores.append(ad_out.score)
            if zs_out.solved:
                zero_shot_solved += 1
            if ad_out.solved:
                adapted_solved += 1
                seed_ok += 1
                adapted_tries.append(ad_try)

            w_nv = BlindPhysicsWorld(
                r_start_b, r_target_b, mu_b,
                perm=p, signs=signs, drag=drag_b, perturber=perturber_b,
            )
            nv_out, _ = _solve_no_vocab(w_nv, budget=budget, seed=6000 + s * 10 + t_idx)
            novocab_scores.append(nv_out.score)
            if nv_out.solved:
                novocab_solved += 1

            w_shuf = BlindPhysicsWorld(
                r_start_b, r_target_b, mu_b,
                perm=p, signs=signs, drag=drag_b, perturber=perturber_b,
            )
            shuf_p = [0, 1, 2, 3]
            rng.shuffle(shuf_p)
            if tuple(shuf_p) == tuple(p):
                shuf_p[0], shuf_p[1] = shuf_p[1], shuf_p[0]
            wrong_binding = BlindBinding(
                perm=tuple(shuf_p),  # type: ignore[arg-type]
                signs=(1, 1, 1, 1),
                mu_hat=binding.mu_hat,
                r_start_hat=binding.r_start_hat,
                probes_used=0,
            )
            _, sh_out, _ = _solve_adapted_4d(w_shuf, schema, wrong_binding, budget=budget)
            shuffled_scores.append(sh_out.score)
            if sh_out.solved:
                shuffled_solved += 1

        if seed_ok == len(test_ratios):
            seed_passes += 1

    best_random_solved = 0
    for r_idx in range(random_schemas):
        r_rng = random.Random(9500 + r_idx)
        r_schema = _random_schema(r_rng)
        r_solved = 0
        for s in range(seeds):
            rng = random.Random(2000 + s)
            mu_b = rng.uniform(0.6, 2.5)
            r_start_b = rng.uniform(0.8, 1.8)
            drag_b = rng.uniform(0.008, 0.022)
            perturber_b = (
                mu_b * rng.uniform(0.06, 0.14),
                r_start_b * rng.uniform(-3.2, -2.2),
                r_start_b * rng.uniform(1.5, 2.8),
            )
            p = [0, 1, 2, 3]
            rng.shuffle(p)
            signs = (rng.choice((-1, 1)), rng.choice((-1, 1)), 1, rng.choice((-1, 1)))
            for rho in test_ratios:
                w_r = BlindPhysicsWorld(
                    r_start_b, r_start_b * rho, mu_b,
                    perm=p, signs=signs, drag=drag_b, perturber=perturber_b,
                )
                b_r = infer_blind_binding(w_r)
                _, out_r, _ = _solve_adapted_4d(w_r, r_schema, b_r, budget=budget)
                if out_r.solved:
                    r_solved += 1
        if r_solved > best_random_solved:
            best_random_solved = r_solved

    mean_tries = sum(adapted_tries) / len(adapted_tries) if adapted_tries else float(budget)
    print(f"Cross-Law Physics Transfer (drag + 3-body, seeds={seeds}, budget={budget}, tasks={total_tasks}):")
    print(f"  Seed passes:       {seed_passes}/{seeds}")
    print(f"  Zero-shot schema:  {zero_shot_solved}/{total_tasks} solved (mean_score={sum(zero_shot_scores)/total_tasks:.3f})")
    print(f"  GlyphCode Adapted: {adapted_solved}/{total_tasks} solved (mean_tries={mean_tries:.2f}, mean_score={sum(adapted_scores)/total_tasks:.3f})")
    print(f"  No-Vocabulary:     {novocab_solved}/{total_tasks} solved (mean_score={sum(novocab_scores)/total_tasks:.3f})")
    print(f"  Shuffled:          {shuffled_solved}/{total_tasks} solved (mean_score={sum(shuffled_scores)/total_tasks:.3f})")
    print(f"  Best-random:       {best_random_solved}/{total_tasks} solved (over {random_schemas} random schemas)")

    passed = (
        adapted_solved >= math.ceil(0.80 * total_tasks)
        and adapted_solved > 2 * max(1, novocab_solved)
        and adapted_solved > 2 * max(1, shuffled_solved)
        and adapted_solved > best_random_solved + max(4, total_tasks // 5)
    )
    print(f"VERDICT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def main() -> int:
    p = argparse.ArgumentParser(description="GlyphCode v8.1 Cross-Law Physics Transfer")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--budget", type=int, default=40)
    p.add_argument("--random-schemas", type=int, default=20)
    args = p.parse_args()
    return run_benchmark(seeds=args.seeds, budget=args.budget, random_schemas=args.random_schemas)


if __name__ == "__main__":
    raise SystemExit(main())

"""GlyphCode v8: Goal-free/unlabeled dynamics binding + compressed maneuver transfer.

Tests whether compressing discovered maneuvers on Source World A (mu=1, r_start=1)
into a frozen low-dimensional schema, combined with dynamics-only channel binding
on an unseen, permuted, sign-flipped World B, solves novel orbits within a tight
verifier budget (simulating reality's clock speed).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple

from physics_env import BlindPhysicsWorld, TransferOutcome, simulate_orbit


@dataclass(frozen=True)
class CompressedManeuverSchema:
    """Frozen dimensionless maneuver schema learned on Source World A."""

    dv1_poly: Tuple[float, ...]     # Polynomial in (rho - 1.0)
    angle1_const: float             # Compressed constant if MDL prefers 0-slope
    coast_poly: Tuple[float, ...]   # Polynomial in (rho - 1.0)
    dv2_poly: Tuple[float, ...]     # Polynomial in (rho - 1.0)
    raw_bits: float
    compressed_bits: float
    compression_ratio: float
    train_scores: Tuple[float, ...]

    def predict_normalized(self, rho: float) -> Tuple[float, float, float, float]:
        x = rho - 1.0
        dv1 = _eval_poly(self.dv1_poly, x)
        coast = max(0.1, _eval_poly(self.coast_poly, x))
        dv2 = _eval_poly(self.dv2_poly, x)
        return dv1, self.angle1_const, coast, dv2


@dataclass(frozen=True)
class BlindBinding:
    """Dynamics-only inferred mapping from anonymous channels to canonical roles."""

    perm: Tuple[int, int, int, int]   # perm[canon_idx] = anon_idx
    signs: Tuple[int, int, int, int]  # sign for (dv1, angle1, coast, dv2)
    mu_hat: float
    r_start_hat: float
    probes_used: int

    def encode(self, dv1: float, angle1: float, coast: float, dv2: float) -> Tuple[float, float, float, float]:
        out = [0.0, 0.0, 0.0, 0.0]
        out[self.perm[0]] = dv1 * self.signs[0]
        out[self.perm[1]] = angle1 * self.signs[1]
        out[self.perm[2]] = abs(coast)
        out[self.perm[3]] = dv2 * self.signs[3]
        return tuple(out)  # type: ignore[return-value]


def _eval_poly(coeffs: Sequence[float], x: float) -> float:
    total = 0.0
    p = 1.0
    for c in coeffs:
        total += c * p
        p *= x
    return total


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[pivot] = mat[pivot], mat[col]
        denom = mat[col][col]
        if abs(denom) < 1e-12:
            denom = 1e-12
        for j in range(col, n + 1):
            mat[col][j] /= denom
        for r in range(n):
            if r != col:
                factor = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _fit_poly(xs: Sequence[float], ys: Sequence[float], degree: int) -> Tuple[float, ...]:
    m = degree + 1
    ata = [[0.0 for _ in range(m)] for _ in range(m)]
    atb = [0.0 for _ in range(m)]
    for x, y in zip(xs, ys):
        powers = [x ** k for k in range(m)]
        for i in range(m):
            atb[i] += powers[i] * y
            for j in range(m):
                ata[i][j] += powers[i] * powers[j]
    for i in range(m):
        ata[i][i] += 1e-9
    return tuple(_solve_linear_system(ata, atb))


def _mdl_cost(xs: Sequence[float], ys: Sequence[float], coeffs: Sequence[float]) -> float:
    """Two-part MDL cost in bits: parameter cost + quantized residual cost."""
    param_bits = len(coeffs) * 16.0
    mse = sum((y - _eval_poly(coeffs, x)) ** 2 for x, y in zip(xs, ys)) / max(1, len(xs))
    residual_bits = len(xs) * 0.5 * math.log2(1.0 + mse / (1e-4 ** 2))
    return param_bits + residual_bits


def _search_world_a_target(r_target: float, seed: int) -> Tuple[Tuple[float, float, float, float], float]:
    """Derivative-free search on Source World A (mu=1.0, r_start=1.0). Zero physics formulas."""
    rng = random.Random(seed)
    best_params = (0.15, 0.0, 5.0, 0.12)
    best_score = -1e9

    # Coarse exploration across 4D control space
    for _ in range(300):
        cand = (
            rng.uniform(0.02, 0.45),
            rng.uniform(-0.6, 0.6),
            rng.uniform(1.5, 11.0),
            rng.uniform(0.02, 0.45),
        )
        sc = simulate_orbit(*cand, r_start=1.0, r_target=r_target, mu=1.0).score
        if sc > best_score:
            best_score = sc
            best_params = cand

    # Coordinate pattern refinement
    steps = [0.06, 0.15, 0.8, 0.06]
    cur = list(best_params)
    for _ in range(6):
        improved = True
        while improved:
            improved = False
            for idx in range(4):
                for direction in (-1.0, 1.0):
                    trial = cur[:]
                    trial[idx] += direction * steps[idx]
                    if idx == 2 and trial[idx] < 0.2:
                        continue
                    sc = simulate_orbit(*trial, r_start=1.0, r_target=r_target, mu=1.0).score
                    if sc > best_score + 1e-6:
                        best_score = sc
                        cur = trial
                        improved = True
        steps = [s * 0.45 for s in steps]

    return tuple(cur), best_score  # type: ignore[return-value]


def learn_compressed_schema(seed: int = 0) -> CompressedManeuverSchema:
    """Discover maneuvers on World A and compress them under two-part MDL."""
    train_rhos = [1.3, 1.6, 1.9, 2.2, 2.5, 2.8]
    xs = [rho - 1.0 for rho in train_rhos]
    dv1s: List[float] = []
    angles: List[float] = []
    coasts: List[float] = []
    dv2s: List[float] = []
    scores: List[float] = []

    for i, rho in enumerate(train_rhos):
        params, sc = _search_world_a_target(r_target=rho, seed=seed * 31 + i)
        dv1s.append(params[0])
        angles.append(params[1])
        coasts.append(params[2])
        dv2s.append(params[3])
        scores.append(sc)

    dv1_poly = _fit_poly(xs, dv1s, degree=2)
    coast_poly = _fit_poly(xs, coasts, degree=2)
    dv2_poly = _fit_poly(xs, dv2s, degree=2)

    # MDL selection on angle1: zero-constant vs linear/quadratic
    angle_zero_cost = _mdl_cost(xs, angles, ())
    angle_poly = _fit_poly(xs, angles, degree=1)
    angle_poly_cost = _mdl_cost(xs, angles, angle_poly)
    angle1_const = 0.0 if angle_zero_cost <= angle_poly_cost else sum(angles) / len(angles)
    angle_bits = 0.0 if angle1_const == 0.0 else 16.0

    raw_bits = len(train_rhos) * 4 * 16.0
    compressed_bits = (
        _mdl_cost(xs, dv1s, dv1_poly)
        + _mdl_cost(xs, coasts, coast_poly)
        + _mdl_cost(xs, dv2s, dv2_poly)
        + angle_bits
    )
    ratio = raw_bits / max(1.0, compressed_bits)

    return CompressedManeuverSchema(
        dv1_poly=dv1_poly,
        angle1_const=angle1_const,
        coast_poly=coast_poly,
        dv2_poly=dv2_poly,
        raw_bits=raw_bits,
        compressed_bits=round(compressed_bits, 2),
        compression_ratio=round(ratio, 2),
        train_scores=tuple(round(s, 4) for s in scores),
    )


def infer_blind_binding(world: BlindPhysicsWorld) -> BlindBinding:
    """Identify channel permutation, signs, r_start, and mu using 5 unlabeled probes."""
    base = world.probe_dynamics((0.0, 0.0, 0.0, 0.0))
    r0 = float(base["r0"])
    ax0 = float(base["ax0"])
    ay0 = float(base["ay0"])
    a0_mag = math.hypot(ax0, ay0)
    mu_hat = a0_mag * (r0 * r0)

    v_init = base["vel_after_burn1"]
    base_pos_coast = base["pos_after_coast"]

    probe_delta = 0.25
    dv1_ch = -1
    dv1_sign = 1
    dv2_ch = -1
    dv2_sign = 1
    coast_ch = -1
    angle1_ch = -1

    for ch in range(4):
        u = [0.0, 0.0, 0.0, 0.0]
        u[ch] = probe_delta
        obs = world.probe_dynamics(u)

        vb1 = obs["vel_after_burn1"]
        vc = obs["vel_after_coast"]
        vb2 = obs["vel_after_burn2"]
        pc = obs["pos_after_coast"]

        dv_b1 = math.hypot(vb1[0] - v_init[0], vb1[1] - v_init[1])
        dv_b2 = math.hypot(vb2[0] - vc[0], vb2[1] - vc[1])
        d_pos = math.hypot(pc[0] - base_pos_coast[0], pc[1] - base_pos_coast[1])

        if dv_b1 > 1e-4:
            dv1_ch = ch
            # Prograde at t=0 is +y
            dv1_sign = 1 if (vb1[1] - v_init[1]) >= 0.0 else -1
        elif dv_b2 > 1e-4:
            dv2_ch = ch
            dot = (vb2[0] - vc[0]) * vc[0] + (vb2[1] - vc[1]) * vc[1]
            dv2_sign = 1 if dot >= 0.0 else -1
        elif d_pos > 1e-4:
            coast_ch = ch
        else:
            angle1_ch = ch

    if -1 in (dv1_ch, angle1_ch, coast_ch, dv2_ch):
        raise RuntimeError(
            f"Failed blind binding: dv1={dv1_ch}, angle1={angle1_ch}, coast={coast_ch}, dv2={dv2_ch}"
        )

    return BlindBinding(
        perm=(dv1_ch, angle1_ch, coast_ch, dv2_ch),
        signs=(dv1_sign, 1, 1, dv2_sign),
        mu_hat=mu_hat,
        r_start_hat=r0,
        probes_used=5,
    )


def _solve_with_schema(
    world: BlindPhysicsWorld,
    schema: CompressedManeuverSchema,
    binding: BlindBinding,
    budget: int,
) -> Tuple[TransferOutcome, int]:
    """Instantiate frozen schema on World B and refine within strict budget."""
    rho = world.r_target / binding.r_start_hat
    dv1_n, ang_n, coast_n, dv2_n = schema.predict_normalized(rho)

    v_scale = math.sqrt(binding.mu_hat / binding.r_start_hat)
    t_scale = math.sqrt((binding.r_start_hat ** 3) / binding.mu_hat)

    cur = [dv1_n * v_scale, ang_n, coast_n * t_scale, dv2_n * v_scale]
    best_out = world.evaluate(binding.encode(*cur))
    tries_to_solve = 1 if best_out.solved else budget + 1

    # Small local refinement in the compressed 3D subspace (dv1, coast, dv2)
    step_sizes = [0.04 * v_scale, 0.25 * t_scale, 0.04 * v_scale]
    canon_indices = [0, 2, 3]
    scale_idx = 0

    while world.eval_count < budget and scale_idx < 3:
        improved = False
        for c_pos, s_val in zip(canon_indices, step_sizes):
            for direction in (-1.0, 1.0):
                if world.eval_count >= budget:
                    break
                trial = cur[:]
                trial[c_pos] += direction * s_val * (0.5 ** scale_idx)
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

    return best_out, tries_to_solve


def _solve_no_vocab(world: BlindPhysicsWorld, budget: int, seed: int) -> Tuple[TransferOutcome, int]:
    """Fresh 4D search on World B without any World A schema or binding."""
    rng = random.Random(seed)
    best_u = [0.0, 0.0, 0.0, 0.0]
    best_out = world.evaluate(best_u)
    tries_to_solve = 1 if best_out.solved else budget + 1

    # Spend half budget on broad 4D exploration, half on local steps
    explore_n = max(4, budget // 2)
    while world.eval_count < explore_n:
        cand = [rng.uniform(-3.0, 3.0) for _ in range(4)]
        out = world.evaluate(cand)
        if out.solved and tries_to_solve > budget:
            tries_to_solve = world.eval_count
        if out.score > best_out.score:
            best_out = out
            best_u = cand

    step = 0.4
    while world.eval_count < budget:
        cand = [v + rng.uniform(-step, step) for v in best_u]
        out = world.evaluate(cand)
        if out.solved and tries_to_solve > budget:
            tries_to_solve = world.eval_count
        if out.score > best_out.score:
            best_out = out
            best_u = cand
        else:
            step *= 0.85

    return best_out, tries_to_solve


def _random_schema(rng: random.Random) -> CompressedManeuverSchema:
    return CompressedManeuverSchema(
        dv1_poly=(rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.2)),
        angle1_const=rng.uniform(-0.5, 0.5),
        coast_poly=(rng.uniform(1.0, 8.0), rng.uniform(-2.0, 4.0), rng.uniform(-1.0, 1.0)),
        dv2_poly=(rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.2)),
        raw_bits=256.0,
        compressed_bits=192.0,
        compression_ratio=1.33,
        train_scores=(),
    )


def run_benchmark(seeds: int = 5, budget: int = 25, random_schemas: int = 20) -> int:
    schema = learn_compressed_schema(seed=0)
    print(
        f"World A Schema: raw={schema.raw_bits:.0f}b -> compressed={schema.compressed_bits:.1f}b "
        f"({schema.compression_ratio:.2f}x), angle1_const={schema.angle1_const:.4f}"
    )

    test_ratios = (1.55, 1.95, 2.45, 2.95)
    total_tasks = seeds * len(test_ratios)

    glyph_solved = 0
    novocab_solved = 0
    shuffled_solved = 0
    glyph_tries: List[int] = []
    glyph_scores: List[float] = []
    novocab_scores: List[float] = []
    shuffled_scores: List[float] = []
    seed_passes = 0

    for s in range(seeds):
        rng = random.Random(1000 + s)
        mu_b = rng.uniform(0.55, 2.8)
        r_start_b = rng.uniform(0.75, 1.9)
        p = [0, 1, 2, 3]
        rng.shuffle(p)
        signs = (rng.choice((-1, 1)), rng.choice((-1, 1)), 1, rng.choice((-1, 1)))

        seed_glyph_ok = 0
        for t_idx, rho in enumerate(test_ratios):
            r_target_b = r_start_b * rho

            # 1. GlyphCode (Compressed Schema + Blind Binding)
            w_glyph = BlindPhysicsWorld(r_start_b, r_target_b, mu_b, perm=p, signs=signs)
            binding = infer_blind_binding(w_glyph)
            g_out, g_try = _solve_with_schema(w_glyph, schema, binding, budget=budget)
            glyph_scores.append(g_out.score)
            if g_out.solved:
                glyph_solved += 1
                seed_glyph_ok += 1
                glyph_tries.append(g_try)

            # 2. No-Vocabulary (Fresh 4D search)
            w_nv = BlindPhysicsWorld(r_start_b, r_target_b, mu_b, perm=p, signs=signs)
            nv_out, _ = _solve_no_vocab(w_nv, budget=budget, seed=5000 + s * 10 + t_idx)
            novocab_scores.append(nv_out.score)
            if nv_out.solved:
                novocab_solved += 1

            # 3. Shuffled Schema (Wrong binding)
            w_shuf = BlindPhysicsWorld(r_start_b, r_target_b, mu_b, perm=p, signs=signs)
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
            sh_out, _ = _solve_with_schema(w_shuf, schema, wrong_binding, budget=budget)
            shuffled_scores.append(sh_out.score)
            if sh_out.solved:
                shuffled_solved += 1

        if seed_glyph_ok == len(test_ratios):
            seed_passes += 1

    # 4. Random Schemas control (using true binding so only schema content is tested)
    best_random_solved = 0
    for r_idx in range(random_schemas):
        r_rng = random.Random(9000 + r_idx)
        r_schema = _random_schema(r_rng)
        r_solved = 0
        for s in range(seeds):
            rng = random.Random(1000 + s)
            mu_b = rng.uniform(0.55, 2.8)
            r_start_b = rng.uniform(0.75, 1.9)
            p = [0, 1, 2, 3]
            rng.shuffle(p)
            signs = (rng.choice((-1, 1)), rng.choice((-1, 1)), 1, rng.choice((-1, 1)))
            for rho in test_ratios:
                w_r = BlindPhysicsWorld(r_start_b, r_start_b * rho, mu_b, perm=p, signs=signs)
                b_r = infer_blind_binding(w_r)
                out_r, _ = _solve_with_schema(w_r, r_schema, b_r, budget=budget)
                if out_r.solved:
                    r_solved += 1
        if r_solved > best_random_solved:
            best_random_solved = r_solved

    mean_tries = sum(glyph_tries) / len(glyph_tries) if glyph_tries else float(budget)
    print(f"Blind Physics Transfer (seeds={seeds}, budget={budget}, tasks={total_tasks}):")
    print(f"  Seed passes:   {seed_passes}/{seeds}")
    print(f"  GlyphCode:     {glyph_solved}/{total_tasks} solved (mean_tries={mean_tries:.2f}, mean_score={sum(glyph_scores)/total_tasks:.3f})")
    print(f"  No-Vocabulary: {novocab_solved}/{total_tasks} solved (mean_score={sum(novocab_scores)/total_tasks:.3f})")
    print(f"  Shuffled:      {shuffled_solved}/{total_tasks} solved (mean_score={sum(shuffled_scores)/total_tasks:.3f})")
    print(f"  Best-random:   {best_random_solved}/{total_tasks} solved (over {random_schemas} random schemas)")

    passed = (
        glyph_solved >= math.ceil(0.9 * total_tasks)
        and glyph_solved > 2 * max(1, novocab_solved)
        and glyph_solved > 2 * max(1, shuffled_solved)
        and glyph_solved > best_random_solved + max(4, total_tasks // 4)
    )
    print(f"VERDICT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def main() -> int:
    p = argparse.ArgumentParser(description="GlyphCode v8 Blind Continuous-Physics Transfer")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--budget", type=int, default=25)
    p.add_argument("--random-schemas", type=int, default=20)
    args = p.parse_args()
    return run_benchmark(seeds=args.seeds, budget=args.budget, random_schemas=args.random_schemas)


if __name__ == "__main__":
    raise SystemExit(main())

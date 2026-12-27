"""Unit tests for GlyphCode v8 blind continuous-physics transfer and fork filter."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from blind_physics import infer_blind_binding
from llm_fork_runner import find_tightest_decision_split, parse_vertex_logprobs
from physics_env import BlindPhysicsWorld, simulate_orbit, simulate_transfer


@dataclass
class _TopTok:
    token: str
    logprob: float


@dataclass
class _TokItem:
    token: str
    top_logprobs: list


class TestBlindPhysics(unittest.TestCase):
    def test_canonical_hohmann_transfer_solves(self) -> None:
        # Analytical Hohmann r=1 -> r=2 (mu=1)
        dv1 = math.sqrt(1.0) * (math.sqrt(2.0 * 2.0 / 3.0) - 1.0)
        dv2 = math.sqrt(1.0 / 2.0) * (1.0 - math.sqrt(2.0 * 1.0 / 3.0))
        coast = math.pi * math.sqrt(((1.0 + 2.0) / 2.0) ** 3)
        out = simulate_orbit(dv1, 0.0, coast, dv2, r_start=1.0, r_target=2.0, mu=1.0)
        self.assertTrue(out.solved)
        self.assertFalse(out.crashed)
        self.assertGreater(out.score, -0.35)
        self.assertAlmostEqual(simulate_transfer(dv1, 0.0, coast, dv2), out.score, places=6)

    def test_crash_returns_penalty(self) -> None:
        score = simulate_transfer(-1.5, 0.0, 2.0, 0.0)
        self.assertEqual(score, -999.0)

    def test_blind_world_roundtrip_and_eval_accounting(self) -> None:
        w = BlindPhysicsWorld(r_start=1.4, r_target=2.8, mu=2.1, seed=7)
        u = w.encode(0.2, -0.1, 3.5, 0.15)
        dv1, ang, coast, dv2 = w.decode(u)
        self.assertAlmostEqual(dv1, 0.2)
        self.assertAlmostEqual(ang, -0.1)
        self.assertAlmostEqual(coast, 3.5)
        self.assertAlmostEqual(dv2, 0.15)

        w.probe_dynamics(u)
        self.assertEqual(w.probe_count, 1)
        self.assertEqual(w.eval_count, 0)

        w.evaluate(u)
        self.assertEqual(w.eval_count, 1)

    def test_infer_blind_binding_recovers_perm_signs_and_mu(self) -> None:
        for seed in range(5):
            rng = random.Random(200 + seed)
            mu = rng.uniform(0.6, 2.9)
            r0 = rng.uniform(0.75, 1.8)
            w = BlindPhysicsWorld(r_start=r0, r_target=r0 * 2.0, mu=mu, seed=seed)
            b = infer_blind_binding(w)
            self.assertEqual(b.perm, w.perm)
            self.assertEqual(b.signs[0], w.signs[0])
            self.assertEqual(b.signs[3], w.signs[3])
            self.assertLess(abs(b.mu_hat - mu) / mu, 0.02)
            self.assertEqual(w.eval_count, 0)

    def test_decision_split_skips_stopwords(self) -> None:
        items = [
            _TokItem("The", [_TopTok("The", math.log(0.51)), _TopTok("A", math.log(0.49))]),
            _TokItem(" ", [_TopTok(" ", math.log(0.99)), _TopTok("\n", math.log(0.01))]),
            _TokItem("Hohmann", [_TopTok("Hohmann", math.log(0.55)), _TopTok("radial", math.log(0.45))]),
        ]
        split = find_tightest_decision_split(items)
        self.assertIsNotNone(split)
        assert split is not None
        self.assertEqual(split["token_a"], "Hohmann")
        self.assertEqual(split["token_b"], "radial")

    def test_parse_vertex_logprobs_and_split(self) -> None:
        raw = {
            "chosenCandidates": [{"token": "The"}, {"token": "Hohmann"}],
            "topCandidates": [
                {
                    "candidates": [
                        {"token": "The", "logProbability": math.log(0.51)},
                        {"token": "A", "logProbability": math.log(0.49)},
                    ]
                },
                {
                    "candidates": [
                        {"token": "Hohmann", "logProbability": math.log(0.56)},
                        {"token": "radial", "logProbability": math.log(0.44)},
                    ]
                },
            ],
        }
        items = parse_vertex_logprobs(raw)
        split = find_tightest_decision_split(items)
        self.assertIsNotNone(split)
        assert split is not None
        self.assertEqual(split["token_a"], "Hohmann")
        self.assertEqual(split["token_b"], "radial")

    def test_drag_and_perturber_alter_trajectory(self) -> None:
        dv1 = math.sqrt(1.0) * (math.sqrt(2.0 * 2.0 / 3.0) - 1.0)
        dv2 = math.sqrt(1.0 / 2.0) * (1.0 - math.sqrt(2.0 * 1.0 / 3.0))
        coast = math.pi * math.sqrt(((1.0 + 2.0) / 2.0) ** 3)
        base = simulate_orbit(dv1, 0.0, coast, dv2, r_start=1.0, r_target=2.0, mu=1.0)
        with_drag = simulate_orbit(dv1, 0.0, coast, dv2, r_start=1.0, r_target=2.0, mu=1.0, drag=0.02)
        with_3body = simulate_orbit(
            dv1, 0.0, coast, dv2, r_start=1.0, r_target=2.0, mu=1.0, perturber=(0.15, -2.5, 2.0)
        )
        self.assertLess(with_drag.final_r, base.final_r)
        self.assertLess(with_drag.score, base.score)
        self.assertNotAlmostEqual(with_3body.final_r, base.final_r, places=3)


if __name__ == "__main__":
    unittest.main()

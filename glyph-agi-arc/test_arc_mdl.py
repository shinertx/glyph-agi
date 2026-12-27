"""Unit tests for GlyphCode ARC-AGI MDL solver and transform verifier sandbox."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arc_llm_bench import run_transform_sandbox, verify_candidate
from arc_mdl_solver import p_rot90, p_scale_2x, search_mdl_program


class TestArcMdl(unittest.TestCase):
    def test_mdl_prefers_shortest_program(self) -> None:
        g1 = [[1, 2], [3, 4]]
        g2 = [[5, 0], [0, 6]]
        pairs = [(g1, p_rot90(g1)), (g2, p_rot90(g2))]
        match = search_mdl_program(pairs, max_depth=2)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.ops, ("rot90",))
        self.assertEqual(match.mdl_length, 1)

    def test_scale_2x_primitive(self) -> None:
        self.assertEqual(p_scale_2x([[1, 2]]), [[1, 1, 2, 2], [1, 1, 2, 2]])

    def test_sandbox_executes_and_catches_errors(self) -> None:
        code_ok = "def transform(grid):\n    return [r[::-1] for r in grid]\n"
        pred, err = run_transform_sandbox(code_ok, [[1, 2], [3, 4]])
        self.assertIsNone(err)
        self.assertEqual(pred, [[2, 1], [4, 3]])

        ok, total, msg = verify_candidate(code_ok, [{"input": [[1, 2]], "output": [[2, 1]]}])
        self.assertEqual((ok, total, msg), (1, 1, ""))

        code_bad = "def transform(grid):\n    return 1 / 0\n"
        pred_bad, err_bad = run_transform_sandbox(code_bad, [[1]])
        self.assertIsNone(pred_bad)
        self.assertIn("ZeroDivisionError", err_bad or "")


if __name__ == "__main__":
    unittest.main()

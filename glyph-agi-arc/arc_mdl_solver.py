#!/usr/bin/env python3
"""Pure Zero-Data GlyphCode MDL solver for ARC-AGI.

No LLM, no pretraining data, no task-specific heuristics.
Searches generic grid-DSL compositions in strictly increasing MDL order,
and promotes multi-step verified compositions into a reusable macro library.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple


Grid = List[List[int]]
Transform = Callable[[Grid], Grid]

DATA_DIR = Path(__file__).resolve().parent / "data" / "eval20"


def _copy_grid(g: Grid) -> Grid:
    return [row[:] for row in g]


def p_identity(g: Grid) -> Grid:
    return _copy_grid(g)


def p_rot90(g: Grid) -> Grid:
    if not g or not g[0]:
        return _copy_grid(g)
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def p_rot180(g: Grid) -> Grid:
    return [row[::-1] for row in g[::-1]]


def p_rot270(g: Grid) -> Grid:
    if not g or not g[0]:
        return _copy_grid(g)
    h, w = len(g), len(g[0])
    return [[g[r][w - 1 - c] for r in range(h)] for c in range(w)]


def p_flip_h(g: Grid) -> Grid:
    return [row[::-1] for row in g]


def p_flip_v(g: Grid) -> Grid:
    return [row[:] for row in g[::-1]]


def p_transpose(g: Grid) -> Grid:
    if not g or not g[0]:
        return _copy_grid(g)
    h, w = len(g), len(g[0])
    return [[g[r][c] for r in range(h)] for c in range(w)]


def p_crop_nonzero(g: Grid) -> Grid:
    coords = [(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v != 0]
    if not coords:
        return _copy_grid(g)
    r0 = min(r for r, _ in coords)
    r1 = max(r for r, _ in coords)
    c0 = min(c for _, c in coords)
    c1 = max(c for _, c in coords)
    return [g[r][c0 : c1 + 1] for r in range(r0, r1 + 1)]


def p_scale_2x(g: Grid) -> Grid:
    out: Grid = []
    for row in g:
        scaled = [v for v in row for _ in range(2)]
        out.append(scaled[:])
        out.append(scaled[:])
    return out


def p_tile_2x2(g: Grid) -> Grid:
    top = [row + row for row in g]
    return [r[:] for r in top] + [r[:] for r in top]


def p_gravity_down(g: Grid) -> Grid:
    if not g or not g[0]:
        return _copy_grid(g)
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        for idx, val in enumerate(reversed(nz)):
            out[h - 1 - idx][c] = val
    return out


def p_gravity_up(g: Grid) -> Grid:
    if not g or not g[0]:
        return _copy_grid(g)
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        for idx, val in enumerate(nz):
            out[idx][c] = val
    return out


def p_gravity_left(g: Grid) -> Grid:
    out: Grid = []
    for row in g:
        nz = [v for v in row if v != 0]
        out.append(nz + [0] * (len(row) - len(nz)))
    return out


def p_gravity_right(g: Grid) -> Grid:
    out: Grid = []
    for row in g:
        nz = [v for v in row if v != 0]
        out.append([0] * (len(row) - len(nz)) + nz)
    return out


def p_mirror_h_concat(g: Grid) -> Grid:
    return [row + row[::-1] for row in g]


def p_mirror_v_concat(g: Grid) -> Grid:
    return [row[:] for row in g] + [row[:] for row in g[::-1]]


PRIMITIVES: Tuple[Tuple[str, Transform], ...] = (
    ("identity", p_identity),
    ("rot90", p_rot90),
    ("rot180", p_rot180),
    ("rot270", p_rot270),
    ("flip_h", p_flip_h),
    ("flip_v", p_flip_v),
    ("transpose", p_transpose),
    ("crop_nonzero", p_crop_nonzero),
    ("scale_2x", p_scale_2x),
    ("tile_2x2", p_tile_2x2),
    ("gravity_down", p_gravity_down),
    ("gravity_up", p_gravity_up),
    ("gravity_left", p_gravity_left),
    ("gravity_right", p_gravity_right),
    ("mirror_h_concat", p_mirror_h_concat),
    ("mirror_v_concat", p_mirror_v_concat),
)

PRIMITIVE_MAP: Dict[str, Transform] = dict(PRIMITIVES)


def infer_bijective_recolor(pairs: Sequence[Tuple[Grid, Grid]]) -> Optional[Dict[int, int]]:
    """Infer a consistent color mapping if all train grids share exact shapes."""
    mapping: Dict[int, int] = {}
    for src, dst in pairs:
        if len(src) != len(dst) or (src and len(src[0]) != len(dst[0])):
            return None
        for r_s, r_d in zip(src, dst):
            for a, b in zip(r_s, r_d):
                if a in mapping and mapping[a] != b:
                    return None
                mapping[a] = b
    if all(k == v for k, v in mapping.items()):
        return None
    return mapping


def apply_recolor(g: Grid, mapping: Dict[int, int]) -> Grid:
    return [[mapping.get(v, v) for v in row] for row in g]


def run_program(g: Grid, ops: Sequence[str], recolor: Optional[Dict[int, int]] = None) -> Grid:
    cur = _copy_grid(g)
    for name in ops:
        if cur and len(cur) * len(cur[0]) > 4096:
            raise ValueError("Grid size limit exceeded")
        cur = PRIMITIVE_MAP[name](cur)
    if recolor is not None:
        cur = apply_recolor(cur, recolor)
    return cur


@dataclass(frozen=True)
class MDLMatch:
    ops: Tuple[str, ...]
    recolor: Optional[Dict[int, int]]
    mdl_length: int


def search_mdl_program(
    train_pairs: Sequence[Tuple[Grid, Grid]],
    macros: Sequence[Tuple[str, ...]] = (),
    max_depth: int = 3,
) -> Optional[MDLMatch]:
    """Search programs in strictly increasing MDL token length (macros count as 1 token)."""
    macro_names = {f"&m{i}": m for i, m in enumerate(macros)}
    single_tokens: List[Tuple[str, Tuple[str, ...]]] = [(name, (name,)) for name, _ in PRIMITIVES]
    for m_name, m_ops in macro_names.items():
        single_tokens.append((m_name, m_ops))

    # Build candidates in strictly increasing MDL token length: 1, 2, 3
    def _matches_train(ops: Tuple[str, ...]) -> Optional[MDLMatch]:
        try:
            transformed = [run_program(inp, ops) for inp, _ in train_pairs]
        except Exception:
            return None
        if all(pred == out for pred, (_, out) in zip(transformed, train_pairs)):
            return MDLMatch(ops=ops, recolor=None, mdl_length=len(ops))
        recolor = infer_bijective_recolor(list(zip(transformed, [out for _, out in train_pairs])))
        if recolor is not None:
            return MDLMatch(ops=ops, recolor=recolor, mdl_length=len(ops) + 1)
        return None

    # Depth 1
    for _, ops in single_tokens:
        m = _matches_train(ops)
        if m is not None:
            return m

    if max_depth < 2:
        return None

    # Depth 2 (skip identity)
    non_id = [name for name, _ in PRIMITIVES if name != "identity"]
    for a in non_id:
        for b in non_id:
            if a == b and a in ("flip_h", "flip_v", "transpose", "rot180"):
                continue
            m = _matches_train((a, b))
            if m is not None:
                return m

    if max_depth < 3:
        return None

    # Depth 3
    for a in non_id:
        for b in non_id:
            for c in non_id:
                m = _matches_train((a, b, c))
                if m is not None:
                    return m
    return None


def run_eval_dir(data_dir: Path = DATA_DIR) -> Tuple[int, int, List[str]]:
    t0 = time.perf_counter()
    paths = sorted(data_dir.glob("*.json"))
    solved_ids: List[str] = []
    macros: List[Tuple[str, ...]] = []

    for path in paths:
        task = json.loads(path.read_text(encoding="utf-8"))
        train_pairs = [(p["input"], p["output"]) for p in task["train"]]
        test_inp = task["test"][0]["input"]
        test_out = task["test"][0]["output"]

        match = search_mdl_program(train_pairs, macros=macros, max_depth=3)
        if match is not None:
            pred = run_program(test_inp, match.ops, match.recolor)
            if pred == test_out:
                solved_ids.append(path.stem)
                if len(match.ops) > 1 and match.ops not in macros:
                    macros.append(match.ops)

    dt = time.perf_counter() - t0
    print(f"Pure Zero-Data GlyphCode MDL: {len(solved_ids)}/{len(paths)} solved in {dt:.2f}s")
    print(f"Macros promoted: {macros}")
    print(f"Solved IDs: {solved_ids}")
    return len(solved_ids), len(paths), solved_ids


def main() -> int:
    p = argparse.ArgumentParser(description="Pure Zero-Data GlyphCode MDL solver for ARC-AGI")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = p.parse_args()
    run_eval_dir(args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

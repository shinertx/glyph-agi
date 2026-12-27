#!/usr/bin/env python3
"""Compiler-style deterministic verifier for GlyphCode (v7 & v7.1).

Exits 0 ONLY when all unit tests, blind-transfer gates, and schema-transfer
gates pass against their controls. Writes a reproducible JSON receipt to
results/latest.json.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import List


ROOT = Path(__file__).resolve().parent
V7_DIR = ROOT / "glyph-agi-v7"
V8_DIR = ROOT / "glyph-agi-v8"
RESULTS_PATH = ROOT / "results" / "latest.json"


@dataclass
class CheckResult:
    name: str
    passed: bool
    seconds: float
    summary: str
    returncode: int


def _run(cmd: List[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def run_unit_tests() -> CheckResult:
    t0 = time.perf_counter()
    total_tests = 0
    all_ok = True
    last_rc = 0
    for target_dir in (V7_DIR, V8_DIR):
        proc = _run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(target_dir), "-p", "test_*.py", "-v"],
            ROOT,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m = re.search(r"Ran (\d+) tests? in", combined)
        if m:
            total_tests += int(m.group(1))
        if proc.returncode != 0 or "\nOK" not in combined:
            all_ok = False
            last_rc = proc.returncode
    dt = time.perf_counter() - t0
    summary = f"{total_tests} tests OK" if all_ok else f"FAILED (rc={last_rc})"
    return CheckResult("unit_tests", all_ok, round(dt, 2), summary, last_rc)


def run_v7_blind_transfer(seeds: int, random_vocabs: int) -> CheckResult:
    t0 = time.perf_counter()
    proc = _run(
        [sys.executable, "main.py", "--seeds", str(seeds), "--random-vocabs", str(random_vocabs)],
        V7_DIR,
    )
    dt = time.perf_counter() - t0
    out = proc.stdout or ""
    m_pass = re.search(r"Seed passes:\s*(\d+/\d+)", out)
    m_mdl = re.search(r"Goal-free MDL:\s*(\d+/\d+)", out)
    m_shuf = re.search(r"Shuffled:\s*(\d+/\d+)", out)
    m_rand = re.search(r"Best-random:\s*(\d+/\d+)", out)
    passed = proc.returncode == 0 and bool(m_pass) and bool(m_mdl)
    summary = (
        f"seeds={m_pass.group(1) if m_pass else '?'} "
        f"mdl={m_mdl.group(1) if m_mdl else '?'} "
        f"shuf={m_shuf.group(1) if m_shuf else '?'} "
        f"rand={m_rand.group(1) if m_rand else '?'}"
    )
    return CheckResult("v7_blind_transfer", passed, round(dt, 2), summary, proc.returncode)


def run_v7_1_schema_transfer(seeds: int, random_schemas: int) -> CheckResult:
    t0 = time.perf_counter()
    proc = _run(
        [
            sys.executable,
            "schema_transfer.py",
            "--miner",
            "context",
            "--seeds",
            str(seeds),
            "--seed-offset",
            "100",
            "--random-schemas",
            str(random_schemas),
        ],
        V7_DIR,
    )
    dt = time.perf_counter() - t0
    out = proc.stdout or ""
    m_pass = re.search(r"Seeds passing:\s*(\d+/\d+)", out)
    m_rand = re.search(r"Mean random maximum:\s*([0-9.]+/\d+)", out)
    supported = "NARROW RELATIONAL-SCHEMA CLAIM SUPPORTED" in out
    passed = proc.returncode == 0 and supported
    summary = (
        f"seeds={m_pass.group(1) if m_pass else '?'} "
        f"rand_max={m_rand.group(1) if m_rand else '?'}"
    )
    return CheckResult("v7_1_schema_transfer", passed, round(dt, 2), summary, proc.returncode)


def run_v8_blind_physics(seeds: int, random_schemas: int) -> CheckResult:
    t0 = time.perf_counter()
    proc = _run(
        [
            sys.executable,
            "blind_physics.py",
            "--seeds",
            str(seeds),
            "--random-schemas",
            str(random_schemas),
        ],
        V8_DIR,
    )
    dt = time.perf_counter() - t0
    out = proc.stdout or ""
    m_g = re.search(r"GlyphCode:\s*(\d+/\d+)", out)
    m_nv = re.search(r"No-Vocabulary:\s*(\d+/\d+)", out)
    m_sh = re.search(r"Shuffled:\s*(\d+/\d+)", out)
    m_rand = re.search(r"Best-random:\s*(\d+/\d+)", out)
    passed = proc.returncode == 0 and "VERDICT: PASS" in out
    summary = (
        f"glyph={m_g.group(1) if m_g else '?'} "
        f"novocab={m_nv.group(1) if m_nv else '?'} "
        f"shuf={m_sh.group(1) if m_sh else '?'} "
        f"rand={m_rand.group(1) if m_rand else '?'}"
    )
    return CheckResult("v8_blind_physics", passed, round(dt, 2), summary, proc.returncode)


def main() -> int:
    p = argparse.ArgumentParser(description="GlyphCode deterministic compiler-style verifier")
    p.add_argument("--full", action="store_true", help="Run full 10-seed / 100-random-control suite")
    args = p.parse_args()

    seeds = 10 if args.full else 3
    rand_n = 100 if args.full else 10

    checks = [
        run_unit_tests(),
        run_v7_blind_transfer(seeds=seeds, random_vocabs=rand_n),
        run_v7_1_schema_transfer(seeds=seeds, random_schemas=rand_n),
        run_v8_blind_physics(seeds=seeds, random_schemas=min(rand_n, 50)),
    ]

    print(f"GlyphCode Verifier ({'FULL' if args.full else 'FAST'} mode: seeds={seeds}, random={rand_n})")
    print("-" * 78)
    print(f"{'CHECK':<22} {'STATUS':<8} {'TIME':>7}   SUMMARY")
    print("-" * 78)
    for c in checks:
        status = "PASS" if c.passed else "FAIL"
        print(f"{c.name:<22} {status:<8} {c.seconds:>6.2f}s   {c.summary}")
    print("-" * 78)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "full" if args.full else "fast",
        "all_passed": all(c.passed for c in checks),
        "checks": [asdict(c) for c in checks],
    }
    tmp = RESULTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, RESULTS_PATH)
    print(f"Receipt: {RESULTS_PATH.relative_to(ROOT)}")

    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

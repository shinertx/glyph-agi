#!/usr/bin/env python3
"""Head-to-head ARC-AGI Eval-20 benchmark on Vertex AI Gemini:
1. Raw gemini-2.5-flash Direct Grid Prediction
2. GlyphCode MDL + Verifier + gemini-2.5-flash (shortest train-verified transform(grid))
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import itertools
import json
import math
import os
from pathlib import Path
import re
import signal
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


Grid = List[List[int]]
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "eval20"
RESULTS_PATH = HERE / "results_eval20.json"


def _resolve_creds_path() -> Optional[Path]:
    env_val = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if env_val and Path(env_val).exists():
        return Path(env_val)
    hermes_env = Path.home() / ".hermes" / ".env"
    if hermes_env.exists():
        for line in hermes_env.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("GOOGLE_APPLICATION_CREDENTIALS="):
                cand = line.split("=", 1)[1].strip().strip("\"'")
                if cand and Path(cand).exists():
                    return Path(cand)
    return None


class VertexGeminiClient:
    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        location: str = "us-central1",
        thinking_budget: int = 2048,
        default_max_tokens: int = 4096,
    ) -> None:
        import requests
        from google.auth.transport.requests import Request
        from google.oauth2 import service_account

        creds_path = _resolve_creds_path()
        if creds_path is None:
            raise RuntimeError("GOOGLE_APPLICATION_CREDENTIALS not found in env or ~/.hermes/.env")
        info = json.loads(creds_path.read_text(encoding="utf-8"))
        self.project_id = info["project_id"]
        self.model = model
        self.location = location
        self.thinking_budget = int(thinking_budget)
        self.default_max_tokens = int(default_max_tokens)
        self._requests = requests
        self._request_adapter = Request()
        self._creds = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )

    def complete(self, prompt: str, temperature: float = 0.2, max_tokens: Optional[int] = None) -> str:
        host = (
            "aiplatform.googleapis.com"
            if self.location == "global"
            else f"{self.location}-aiplatform.googleapis.com"
        )
        url = (
            f"https://{host}/v1/"
            f"projects/{self.project_id}/locations/{self.location}/"
            f"publishers/google/models/{self.model}:generateContent"
        )
        tok_limit = self.default_max_tokens if max_tokens is None else int(max_tokens)
        gen_cfg: Dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": tok_limit,
        }
        if self.thinking_budget >= 0:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}

        for attempt in range(2):
            if not self._creds.valid:
                self._creds.refresh(self._request_adapter)
            try:
                resp = self._requests.post(
                    url,
                    headers={"Authorization": f"Bearer {self._creds.token}"},
                    json={
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": gen_cfg,
                    },
                    timeout=120,
                )
            except self._requests.Timeout:
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                raise
            if resp.status_code == 429 and attempt == 0:
                time.sleep(2.0)
                continue
            if not resp.ok:
                raise RuntimeError(f"Vertex AI HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            cand = (data.get("candidates") or [{}])[0]
            parts = (cand.get("content") or {}).get("parts") or []
            return "".join(str(p.get("text", "")) for p in parts if not p.get("thought"))
        raise RuntimeError("Vertex AI failed after retry")


def _format_grid(g: Grid) -> str:
    return "\n".join(" ".join(str(v) for v in row) for row in g)


def _format_task_prompt(task: Dict[str, Any]) -> str:
    lines = ["Training examples (input -> output):"]
    for idx, pair in enumerate(task["train"], 1):
        lines.append(f"\nExample {idx} INPUT ({len(pair['input'])}x{len(pair['input'][0])}):")
        lines.append(_format_grid(pair["input"]))
        lines.append(f"Example {idx} OUTPUT ({len(pair['output'])}x{len(pair['output'][0])}):")
        lines.append(_format_grid(pair["output"]))
    test_inp = task["test"][0]["input"]
    lines.append(f"\nTest INPUT ({len(test_inp)}x{len(test_inp[0])}):")
    lines.append(_format_grid(test_inp))
    return "\n".join(lines)


def _extract_grid_json(text: str) -> Optional[Grid]:
    # Try fenced JSON or raw 2D array
    blocks = re.findall(r"\[\s*\[.*?\]\s*\]", text, re.DOTALL)
    for blk in reversed(blocks):
        try:
            arr = json.loads(blk)
            if (
                isinstance(arr, list)
                and arr
                and all(isinstance(r, list) and all(isinstance(x, int) for x in r) for r in arr)
            ):
                return arr
        except (ValueError, TypeError):
            continue
    return None


def _extract_python_candidates(text: str) -> List[str]:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidates: List[str] = []
    for blk in blocks:
        if "def transform" in blk:
            candidates.append(blk.strip())
    if not candidates and "def transform" in text:
        idx = text.find("def transform")
        candidates.append(text[idx:].strip())
    return candidates


def _normalize_grid(val: Any) -> Optional[Grid]:
    if not isinstance(val, (list, tuple)) or not val:
        return None
    out: Grid = []
    width: Optional[int] = None
    for row in val:
        if not isinstance(row, (list, tuple)) or not row:
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
        out.append([int(x) for x in row])
    return out


class _Timeout(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _Timeout()


def run_transform_sandbox(code: str, grid: Grid, timeout_sec: int = 1) -> Tuple[Optional[Grid], Optional[str]]:
    """Execute candidate `def transform(grid):` in a restricted stdlib-only namespace."""
    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
        "enumerate": enumerate, "filter": filter, "float": float, "int": int,
        "len": len, "list": list, "map": map, "max": max, "min": min,
        "range": range, "reversed": reversed, "round": round, "set": set,
        "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
        "ValueError": ValueError, "IndexError": IndexError, "KeyError": KeyError,
    }
    ns: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "math": math,
        "copy": copy,
        "itertools": itertools,
        "Counter": Counter,
    }
    has_sigalrm = hasattr(signal, "SIGALRM")
    old_handler = None
    try:
        if has_sigalrm:
            old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(timeout_sec)
        exec(compile(code, "<candidate>", "exec"), ns, ns)
        fn = ns.get("transform")
        if not callable(fn):
            return None, "transform(grid) not defined"
        raw = fn([row[:] for row in grid])
        norm = _normalize_grid(raw)
        if norm is None:
            return None, "transform(grid) returned invalid grid"
        return norm, None
    except _Timeout:
        return None, "timeout"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        if has_sigalrm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


def verify_candidate(code: str, train_pairs: Sequence[Dict[str, Any]]) -> Tuple[int, int, str]:
    """Return (passed_count, total_count, first_failure_msg)."""
    passed = 0
    first_err = ""
    for idx, pair in enumerate(train_pairs, 1):
        pred, err = run_transform_sandbox(code, pair["input"])
        if err is not None:
            if not first_err:
                first_err = f"Example {idx} error: {err}"
            continue
        if pred == pair["output"]:
            passed += 1
        elif not first_err:
            exp = pair["output"]
            assert pred is not None
            first_err = (
                f"Example {idx} mismatch: got shape {len(pred)}x{len(pred[0])}, "
                f"expected {len(exp)}x{len(exp[0])}.\nGot:\n{_format_grid(pred[:8])}"
            )
    return passed, len(train_pairs), first_err


def _mdl_code_length(code: str) -> int:
    """MDL proxy: stripped non-whitespace character count."""
    return len("".join(code.split()))


def solve_direct(client: VertexGeminiClient, task: Dict[str, Any]) -> bool:
    prompt = (
        f"{_format_task_prompt(task)}\n\n"
        "Predict the exact Test OUTPUT grid. Return ONLY a JSON 2D array of integers, e.g. [[1, 0], [0, 1]]."
    )
    text = client.complete(prompt, temperature=0.0)
    pred = _extract_grid_json(text)
    return pred == task["test"][0]["output"]


def solve_glyph_mdl(
    client: VertexGeminiClient,
    task: Dict[str, Any],
) -> Tuple[bool, bool, Optional[int]]:
    """Return (train_verified, test_solved, mdl_len)."""
    task_text = _format_task_prompt(task)
    train_pairs = task["train"]

    p1 = (
        f"{task_text}\n\n"
        "Propose up to 3 distinct, minimal Python functions `def transform(grid):` (pure Python, "
        "no imports needed — `math`, `copy`, `itertools`, `Counter` are already available). "
        "Prefer the shortest, simplest rule that explains all training examples. "
        "Put each candidate in its own ```python ... ``` block."
    )
    candidates = _extract_python_candidates(client.complete(p1, temperature=0.2))

    verified: List[Tuple[int, str]] = []
    best_near: Optional[Tuple[int, str, str]] = None

    for code in candidates[:3]:
        ok, total, err = verify_candidate(code, train_pairs)
        if ok == total:
            verified.append((_mdl_code_length(code), code))
        else:
            if best_near is None or ok > best_near[0]:
                best_near = (ok, code, err)

    # Pass 2 refinement only if nothing passed 100% of train pairs
    if not verified and best_near is not None:
        _, prev_code, prev_err = best_near
        p2 = (
            f"{task_text}\n\n"
            f"Previous candidate failed training verification:\n```python\n{prev_code}\n```\n"
            f"Failure:\n{prev_err}\n\n"
            "Propose 2 concise, corrected `def transform(grid):` candidates in ```python ... ``` blocks."
        )
        for code in _extract_python_candidates(client.complete(p2, temperature=0.2))[:2]:
            ok, total, _ = verify_candidate(code, train_pairs)
            if ok == total:
                verified.append((_mdl_code_length(code), code))

    if not verified:
        return False, False, None

    # MDL selection: shortest verified program
    verified.sort(key=lambda row: row[0])
    mdl_len, best_code = verified[0]
    test_pred, err = run_transform_sandbox(best_code, task["test"][0]["input"])
    test_solved = (err is None) and (test_pred == task["test"][0]["output"])
    return True, test_solved, mdl_len


def run_benchmark(
    data_dir: Path = DATA_DIR,
    model: str = "gemini-2.5-flash",
    location: str = "us-central1",
    thinking_budget: int = 2048,
    max_tokens: int = 4096,
    out_path: Path = RESULTS_PATH,
) -> int:
    client = VertexGeminiClient(
        model=model,
        location=location,
        thinking_budget=thinking_budget,
        default_max_tokens=max_tokens,
    )
    paths = sorted(data_dir.glob("*.json"))
    if not paths:
        raise SystemExit(f"No ARC tasks found in {data_dir}")

    direct_solved = 0
    mdl_train_verified = 0
    mdl_test_solved = 0
    rows: List[Dict[str, Any]] = []

    for idx, path in enumerate(paths, 1):
        task = json.loads(path.read_text(encoding="utf-8"))
        d_ok = solve_direct(client, task)
        t_ver, m_ok, mdl_len = solve_glyph_mdl(client, task)
        if d_ok:
            direct_solved += 1
        if t_ver:
            mdl_train_verified += 1
        if m_ok:
            mdl_test_solved += 1
        rows.append({
            "task_id": path.stem,
            "direct_solved": d_ok,
            "mdl_train_verified": t_ver,
            "mdl_test_solved": m_ok,
            "mdl_len": mdl_len,
        })
        print(
            f"[{idx:02d}/{len(paths):02d}] {path.stem} | "
            f"direct={'PASS' if d_ok else 'fail'} | "
            f"glyph_mdl={'PASS' if m_ok else ('train_only' if t_ver else 'fail')}"
            + (f" (len={mdl_len})" if mdl_len else ""),
            flush=True,
        )

    summary = {
        "model": model,
        "location": location,
        "thinking_budget": thinking_budget,
        "max_tokens": max_tokens,
        "task_count": len(paths),
        "direct_solved": direct_solved,
        "glyph_mdl_train_verified": mdl_train_verified,
        "glyph_mdl_test_solved": mdl_test_solved,
        "tasks": rows,
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ARC-AGI Eval-20 Summary (model={model}, location={location}, thinkingBudget={thinking_budget}) ===")
    print(f"Raw {model} (Direct):             {direct_solved}/{len(paths)}")
    print(f"GlyphCode MDL + Verifier + {model}: {mdl_test_solved}/{len(paths)} (train_verified={mdl_train_verified}/{len(paths)})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="ARC-AGI Eval-20 Head-to-Head Vertex Benchmark")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--model", default="gemini-2.5-flash")
    p.add_argument("--location", default="us-central1")
    p.add_argument("--thinking-budget", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = p.parse_args()
    return run_benchmark(
        data_dir=args.data_dir,
        model=args.model,
        location=args.location,
        thinking_budget=args.thinking_budget,
        max_tokens=args.max_tokens,
        out_path=args.out,
    )


if __name__ == "__main__":
    raise SystemExit(main())

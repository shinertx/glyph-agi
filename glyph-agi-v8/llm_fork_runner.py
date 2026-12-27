"""LLM uncertainty-forking runner against the 2D Newtonian verifier.

Upgrades the logprob-forking pattern with a stopword/decision-token filter
so forks happen at genuine strategy or numeric choices rather than grammar filler,
and supports both `--mode blind` (unseen anonymous channels + optional World A
compressed schema) and `--mode textbook` (canonical r=1 -> r=2 Hohmann check).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from typing import Any, Dict, Iterable, Optional

from blind_physics import infer_blind_binding, learn_compressed_schema
from physics_env import BlindPhysicsWorld, simulate_transfer


STOPWORDS = {
    "the", "a", "an", "to", "of", "in", "is", "we", "for", "and", "or",
    "that", "this", "with", "use", "by", "be", "as", "at", "on", "from",
    "it", "if", "so", "can", "will", "are", "was", "were", "has", "have",
    "had", "not", "but", "then", "than", "into", "let", "our", "you", "your",
}


def _is_decision_token(tok: str) -> bool:
    s = tok.strip()
    if not s or not any(ch.isalnum() for ch in s):
        return False
    if s.lower() in STOPWORDS:
        return False
    return True


def find_tightest_decision_split(token_logprobs: Iterable[Any]) -> Optional[Dict[str, Any]]:
    """Find the tightest non-stopword token split where top-1 and top-2 probs are closest."""
    best: Optional[Dict[str, Any]] = None
    prefix_tokens = []

    for i, item in enumerate(token_logprobs):
        top = getattr(item, "top_logprobs", None) or []
        if len(top) >= 2:
            t1, t2 = top[0].token, top[1].token
            p1, p2 = math.exp(top[0].logprob), math.exp(top[1].logprob)
            if _is_decision_token(t1) and _is_decision_token(t2):
                gap = abs(p1 - p2)
                # Slight priority boost for numeric/parameter splits over prose words
                both_numeric = any(c.isdigit() for c in t1) and any(c.isdigit() for c in t2)
                effective_gap = gap * (0.5 if both_numeric else 1.0)
                if best is None or effective_gap < best["effective_gap"]:
                    best = {
                        "index": i,
                        "prefix": "".join(prefix_tokens),
                        "token_a": t1,
                        "prob_a": p1,
                        "token_b": t2,
                        "prob_b": p2,
                        "gap": gap,
                        "effective_gap": effective_gap,
                    }
        prefix_tokens.append(item.token)

    return best


def _extract_json(text: str) -> Dict[str, float]:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model output: {text!r}")
    return {k: float(v) for k, v in json.loads(match.group(0)).items()}


def _complete_branch(
    client: Any,
    model: str,
    base_prompt: str,
    prefix: str,
    forced_token: str,
    keys_hint: str,
) -> Dict[str, float]:
    prompt = (
        f"{base_prompt}\n\n"
        f"Continue directly from this exact reasoning prefix:\n"
        f"{prefix}{forced_token}\n\n"
        f"End with a single JSON object containing numeric keys: {keys_hint}."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return _extract_json(resp.choices[0].message.content or "")


def _run_fork(client: Any, model: str, base_prompt: str, keys_hint: str, grade_fn: Any) -> None:
    seed = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": base_prompt}],
        logprobs=True,
        top_logprobs=2,
        max_tokens=140,
        temperature=0.0,
    )
    split = find_tightest_decision_split(seed.choices[0].logprobs.content)
    if split is None:
        print("No non-stopword split found; running single completion.")
        params = _complete_branch(client, model, base_prompt, "", "", keys_hint)
        print(f"Single -> params={params} | {grade_fn(params)}")
        return

    print(
        f"Caught decision split: '{split['token_a']}' ({split['prob_a']:.0%}) "
        f"vs '{split['token_b']}' ({split['prob_b']:.0%})\n"
    )
    for label, tok in [("Branch A", split["token_a"]), ("Branch B", split["token_b"])]:
        params = _complete_branch(client, model, base_prompt, split["prefix"], tok, keys_hint)
        print(f"{label} ('{tok}') -> params={params} | {grade_fn(params)}")


def run_textbook(client: Any, model: str) -> None:
    base_prompt = (
        "Design a 2-burn orbital transfer from circular orbit r=1.0 to r=2.0 (mu=1.0). "
        "Briefly reason about whether to use a direct Hohmann transfer or an off-angle radial burn, "
        "then give exact numbers for dv1, angle1 (radians), coast time, and dv2."
    )
    keys_hint = 'dv1, angle1, coast, dv2. Example: {"dv1": 0.15, "angle1": 0.0, "coast": 5.7, "dv2": 0.12}'
    _run_fork(
        client,
        model,
        base_prompt,
        keys_hint,
        lambda p: f"physics_score={simulate_transfer(**p):.4f}",
    )


def run_blind(client: Any, model: str) -> None:
    world = BlindPhysicsWorld(r_start=1.35, r_target=2.70, mu=1.8, seed=42)
    binding = infer_blind_binding(world)
    schema = learn_compressed_schema(seed=0)

    # Probe telemetry summary (no physics labels, no target/score)
    probe_lines = []
    for ch in range(4):
        u = [0.0, 0.0, 0.0, 0.0]
        u[ch] = 0.25
        obs = world.probe_dynamics(u)
        probe_lines.append(
            f"  u[{ch}]=+0.25 -> vel_after_b1={tuple(round(x, 3) for x in obs['vel_after_burn1'])}, "
            f"pos_after_coast={tuple(round(x, 3) for x in obs['pos_after_coast'])}, "
            f"vel_after_b2={tuple(round(x, 3) for x in obs['vel_after_burn2'])}"
        )

    uncompressed_prompt = (
        "You are controlling an unknown 4-channel dynamical system with anonymous dials (u0, u1, u2, u3).\n"
        "Unlabeled probe responses from rest state:\n"
        + "\n".join(probe_lines)
        + "\nGoal: reach target invariant state at radius ratio 2.0 from r_start=1.35.\n"
        "Reason briefly about which channel controls which phase and pick exact values for u0, u1, u2, u3."
    )

    rho = world.r_target / binding.r_start_hat
    dv1_n, ang_n, coast_n, dv2_n = schema.predict_normalized(rho)
    v_scale = math.sqrt(binding.mu_hat / binding.r_start_hat)
    t_scale = math.sqrt((binding.r_start_hat ** 3) / binding.mu_hat)
    hint_u = binding.encode(dv1_n * v_scale, ang_n, coast_n * t_scale, dv2_n * v_scale)

    compressed_prompt = (
        f"{uncompressed_prompt}\n\n"
        f"Frozen World-A compressed schema + dynamics-only binding estimate:\n"
        f"  estimated_scales: mu_hat={binding.mu_hat:.3f}, r_start_hat={binding.r_start_hat:.3f}\n"
        f"  channel_map (dv1, angle1, coast, dv2) -> {binding.perm}, signs={binding.signs}\n"
        f"  schema_prediction_u: {[round(x, 4) for x in hint_u]}\n"
        "Decide whether to adopt or slightly refine schema_prediction_u."
    )

    keys_hint = 'u0, u1, u2, u3. Example: {"u0": 0.1, "u1": 0.0, "u2": 5.0, "u3": 0.1}'

    def grade(p: Dict[str, float]) -> str:
        out = world.evaluate((p["u0"], p["u1"], p["u2"], p["u3"]))
        return f"score={out.score:.4f} solved={out.solved}"

    print("=== 1. Uncompressed Blind LLM Fork ===")
    _run_fork(client, model, uncompressed_prompt, keys_hint, grade)
    print("\n=== 2. Compressed-Schema + Blind-Binding LLM Fork ===")
    _run_fork(client, model, compressed_prompt, keys_hint, grade)


def main() -> int:
    p = argparse.ArgumentParser(description="GlyphCode v8 LLM Uncertainty-Fork Runner")
    p.add_argument("--mode", choices=("blind", "textbook"), default="blind")
    p.add_argument("--model", default="gpt-4o-mini")
    args = p.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set.")
        print("Run: OPENAI_API_KEY=<your-key> python3 glyph-agi-v8/llm_fork_runner.py --mode blind")
        return 0

    from openai import OpenAI

    client = OpenAI()
    if args.mode == "textbook":
        run_textbook(client, args.model)
    else:
        run_blind(client, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

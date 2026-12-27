"""LLM uncertainty-forking runner against the 2D Newtonian verifier.

Upgrades the logprob-forking pattern with a stopword/decision-token filter
so forks happen at genuine strategy or numeric choices rather than grammar filler,
and supports both `--mode blind` (unseen anonymous channels + optional World A
compressed schema) and `--mode textbook` (canonical r=1 -> r=2 Hohmann check).

Default provider is Vertex AI (`gemini-2.5-flash` with `responseLogprobs=True`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Protocol

from blind_physics import infer_blind_binding, learn_compressed_schema
from physics_env import BlindPhysicsWorld, simulate_transfer


STOPWORDS = {
    "the", "a", "an", "to", "of", "in", "is", "we", "for", "and", "or",
    "that", "this", "with", "use", "by", "be", "as", "at", "on", "from",
    "it", "if", "so", "can", "will", "are", "was", "were", "has", "have",
    "had", "not", "but", "then", "than", "into", "let", "our", "you", "your",
}


@dataclass(frozen=True)
class TopToken:
    token: str
    logprob: float


@dataclass(frozen=True)
class TokenLogprobItem:
    token: str
    top_logprobs: List[TopToken]


class ForkLLMBackend(Protocol):
    def generate_with_logprobs(self, prompt: str, max_tokens: int = 256) -> List[TokenLogprobItem]:
        ...

    def complete(self, prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
        ...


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


def parse_vertex_logprobs(logprobs_result: Dict[str, Any]) -> List[TokenLogprobItem]:
    """Convert Vertex AI logprobsResult into TokenLogprobItem list."""
    chosen = logprobs_result.get("chosenCandidates") or []
    top_steps = logprobs_result.get("topCandidates") or []
    items: List[TokenLogprobItem] = []
    for idx, ch in enumerate(chosen):
        step_top = top_steps[idx].get("candidates", []) if idx < len(top_steps) else []
        top_list = [
            TopToken(token=str(c.get("token", "")), logprob=float(c.get("logProbability", -99.0)))
            for c in step_top
        ]
        items.append(TokenLogprobItem(token=str(ch.get("token", "")), top_logprobs=top_list))
    return items


class VertexGeminiBackend:
    """Vertex AI REST backend using service-account credentials and responseLogprobs."""

    def __init__(self, model: str = "gemini-2.5-flash", location: str = "us-central1") -> None:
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
        self._requests = requests
        self._request_adapter = Request()
        self._creds = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )

    def _endpoint(self) -> str:
        return (
            f"https://{self.location}-aiplatform.googleapis.com/v1/"
            f"projects/{self.project_id}/locations/{self.location}/"
            f"publishers/google/models/{self.model}:generateContent"
        )

    def _call(self, prompt: str, gen_cfg: Dict[str, Any]) -> Dict[str, Any]:
        if not self._creds.valid:
            self._creds.refresh(self._request_adapter)
        resp = self._requests.post(
            self._endpoint(),
            headers={"Authorization": f"Bearer {self._creds.token}"},
            json={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            },
            timeout=60,
        )
        if not resp.ok:
            raise RuntimeError(f"Vertex AI HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    def generate_with_logprobs(self, prompt: str, max_tokens: int = 256) -> List[TokenLogprobItem]:
        cfg = {
            "temperature": 0.0,
            "maxOutputTokens": max_tokens,
            "responseLogprobs": True,
            "logprobs": 2,
            "thinkingConfig": {"thinkingBudget": 0},
        }
        data = self._call(prompt, cfg)
        cand = (data.get("candidates") or [{}])[0]
        return parse_vertex_logprobs(cand.get("logprobsResult") or {})

    def complete(self, prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
        cfg = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingBudget": 0},
        }
        data = self._call(prompt, cfg)
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        return "".join(str(p.get("text", "")) for p in parts)


class OpenAIBackend:
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model

    def generate_with_logprobs(self, prompt: str, max_tokens: int = 140) -> List[TokenLogprobItem]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            logprobs=True,
            top_logprobs=2,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        items: List[TokenLogprobItem] = []
        for item in resp.choices[0].logprobs.content:
            top = [TopToken(token=t.token, logprob=t.logprob) for t in (item.top_logprobs or [])]
            items.append(TokenLogprobItem(token=item.token, top_logprobs=top))
        return items

    def complete(self, prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""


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
    matches = re.findall(r"\{[^{}]*\}", text, re.DOTALL)
    for m in reversed(matches):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict) and obj:
                return {k: float(v) for k, v in obj.items()}
        except (ValueError, TypeError):
            continue
    raise ValueError(f"No valid numeric JSON object found in model output: {text!r}")


def _complete_branch(
    backend: ForkLLMBackend,
    base_prompt: str,
    prefix: str,
    forced_token: str,
    keys_hint: str,
) -> Dict[str, float]:
    prompt = (
        f"{base_prompt}\n\n"
        f"Continue from this exact reasoning prefix:\n"
        f"{prefix}{forced_token}\n\n"
        f"IMPORTANT: Do NOT write a long derivation. Write at most 2 short sentences, "
        f"then immediately output a single JSON object containing numeric keys: {keys_hint}."
    )
    return _extract_json(backend.complete(prompt, temperature=0.2, max_tokens=2048))


def _run_fork(backend: ForkLLMBackend, base_prompt: str, keys_hint: str, grade_fn: Any) -> None:
    items = backend.generate_with_logprobs(base_prompt, max_tokens=200)
    split = find_tightest_decision_split(items)
    if split is None:
        print("No non-stopword split found; running single completion.")
        params = _complete_branch(backend, base_prompt, "", "", keys_hint)
        print(f"Single -> params={params} | {grade_fn(params)}")
        return

    print(
        f"Caught decision split: '{split['token_a']}' ({split['prob_a']:.0%}) "
        f"vs '{split['token_b']}' ({split['prob_b']:.0%})\n"
    )
    for label, tok in [("Branch A", split["token_a"]), ("Branch B", split["token_b"])]:
        params = _complete_branch(backend, base_prompt, split["prefix"], tok, keys_hint)
        print(f"{label} ('{tok}') -> params={params} | {grade_fn(params)}")


def run_textbook(backend: ForkLLMBackend) -> None:
    base_prompt = (
        "Design a 2-burn orbital transfer from circular orbit r=1.0 to r=2.0 (mu=1.0). "
        "Briefly reason about whether to use a direct Hohmann transfer or an off-angle radial burn, "
        "then give exact numbers for dv1, angle1 (radians), coast time, and dv2."
    )
    keys_hint = 'dv1, angle1, coast, dv2. Example: {"dv1": 0.15, "angle1": 0.0, "coast": 5.7, "dv2": 0.12}'
    _run_fork(
        backend,
        base_prompt,
        keys_hint,
        lambda p: f"physics_score={simulate_transfer(**p):.4f}",
    )


def run_blind(backend: ForkLLMBackend) -> None:
    world = BlindPhysicsWorld(r_start=1.35, r_target=2.70, mu=1.8, seed=42)
    binding = infer_blind_binding(world)
    schema = learn_compressed_schema(seed=0)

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
    _run_fork(backend, uncompressed_prompt, keys_hint, grade)
    print("\n=== 2. Compressed-Schema + Blind-Binding LLM Fork ===")
    _run_fork(backend, compressed_prompt, keys_hint, grade)


def main() -> int:
    p = argparse.ArgumentParser(description="GlyphCode v8 LLM Uncertainty-Fork Runner")
    p.add_argument("--provider", choices=("vertex", "openai"), default="vertex")
    p.add_argument("--model", default=None)
    p.add_argument("--location", default="us-central1")
    p.add_argument("--mode", choices=("blind", "textbook"), default="blind")
    args = p.parse_args()

    model = args.model or ("gemini-2.5-flash" if args.provider == "vertex" else "gpt-4o-mini")
    if args.provider == "vertex":
        if _resolve_creds_path() is None:
            print("GOOGLE_APPLICATION_CREDENTIALS not found in env or ~/.hermes/.env.")
            return 0
        backend: ForkLLMBackend = VertexGeminiBackend(model=model, location=args.location)
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            print("OPENAI_API_KEY is not set.")
            return 0
        backend = OpenAIBackend(model=model)

    if args.mode == "textbook":
        run_textbook(backend)
    else:
        run_blind(backend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

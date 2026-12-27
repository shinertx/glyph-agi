"""
GlyphCode Compressor v4.0 — Goal-Free Program Synthesis

The Compressor finds the shortest glyph program that REPRODUCES an observed
trajectory. There is no goal, no reward, no fitness function other than:
"does this program do what was observed?"

Fitness = trajectory_match_ratio × (1 + compression_bonus)

trajectory_match_ratio: fraction of observed actions correctly reproduced
compression_bonus: small bonus for shorter programs (compression pressure)

This is the core claim: compression of observations alone should discover
useful structure. No goals needed.
"""
from typing import List, Callable, Optional, Dict
from core.interpreter import lex, Parser, program_length
from core.executor import execute, Context
from core.vocabulary import Vocabulary


DIRECTIONS = ["right", "down", "up", "left"]
SENSORS = ["free_right", "free_down", "free_up", "free_left"]


class TrajectoryCompressor:
    """
    Beam search that optimises for trajectory reproduction, not goal-seeking.
    """

    def __init__(self, beam_width: int = 20, max_depth: int = 10):
        self.beam_width = beam_width
        self.max_depth = max_depth

    # ── Trajectory matching ───────────────────────────────────────────────

    @staticmethod
    def _run_and_record(code: str, env, vocab=None, max_steps=200) -> List[str]:
        """Execute a program, return the sequence of actions taken."""
        ctx = Context(max_steps=max_steps)
        try:
            tokens = lex(code)
            ast = Parser(tokens).parse()
            execute(ast, ctx, env, vocab)
        except Exception:
            pass
        return [entry[1] for entry in ctx.logs if entry[0] == "ACT"]

    @staticmethod
    def match_ratio(predicted: List[str], observed: List[str]) -> float:
        """
        What fraction of observed actions does the program reproduce?
        Compare step-by-step. Longer predictions aren't penalised
        (the program just does more than was observed).
        """
        if not observed:
            return 0.0
        matches = 0
        for i in range(min(len(predicted), len(observed))):
            if predicted[i] == observed[i]:
                matches += 1
        return matches / len(observed)

    # ── Scoring ───────────────────────────────────────────────────────────

    def _score(
        self,
        code: str,
        trajectories: List[List[str]],  # list of observed action sequences
        env_factories: List[Callable],   # matching environment factories
        vocab: Optional[Vocabulary] = None,
    ) -> float:
        """
        Score = average trajectory match × (1 + compression bonus).
        
        Pure observation fitness. No goals anywhere.
        """
        if not trajectories:
            return 0.0

        total_match = 0.0
        for traj, factory in zip(trajectories, env_factories):
            env = factory()
            predicted = self._run_and_record(code, env, vocab)
            total_match += self.match_ratio(predicted, traj)

        avg_match = total_match / len(trajectories)

        # Compression bonus: shorter programs score slightly higher
        # when match ratio is equal. This IS the compression pressure.
        tok_count = program_length(code)
        compression = 0.1 * (20.0 / max(tok_count, 1))

        return avg_match * (1.0 + compression)

    # ── Expansion ─────────────────────────────────────────────────────────

    def _expand(self, code: str, vocab: Optional[Vocabulary] = None) -> List[str]:
        prefix = "~@"
        logic = code[2:] if code.startswith("~@") else code
        candidates: List[str] = []

        # Raw actions
        for d in DIRECTIONS:
            candidates.append(f"{prefix}{logic}*${d}")

        # Conditionals
        for sensor in SENSORS:
            direction = sensor.split("_")[1]
            candidates.append(f"{prefix}{logic}?{sensor}{{*${direction}}}")
            for alt in DIRECTIONS:
                if alt != direction:
                    candidates.append(
                        f"{prefix}{logic}?{sensor}{{*${direction}}}|{{*${alt}}}"
                    )

        # Nested conditionals (all priority orderings)
        NESTED = [
            "?free_right{*$right}|{?free_down{*$down}|{*$up}}",
            "?free_down{*$down}|{?free_right{*$right}|{*$up}}",
            "?free_left{*$left}|{?free_down{*$down}|{*$up}}",
            "?free_left{*$left}|{?free_up{*$up}|{*$down}}",
            "?free_down{*$down}|{?free_left{*$left}|{*$right}}",
            "?free_up{*$up}|{?free_right{*$right}|{*$down}}",
            "?free_right{*$right}|{?free_up{*$up}|{*$left}}",
            "?free_right{*$right}|{?free_left{*$left}|{*$down}}",
        ]
        for pat in NESTED:
            candidates.append(f"{prefix}{logic}{pat}")

        # Loops
        if logic and not logic.startswith("#"):
            for n in [3, 5, 8, 12, 15, 20, 25, 30]:
                candidates.append(f"{prefix}#{n}{{{logic}}}")

        if logic.startswith("#") and "{" in logic:
            brace_start = logic.index("{")
            inner = logic[brace_start:]
            for n in [3, 5, 8, 12, 15, 20, 25, 30]:
                candidates.append(f"{prefix}#{n}{inner}")

        # Evolved vocabulary
        if vocab:
            for sym in vocab.symbols:
                candidates.append(f"{prefix}{logic}{sym}")
                for n in [5, 8, 12, 15, 20]:
                    candidates.append(f"{prefix}#{n}{{{sym}}}")
                if logic:
                    for n in [5, 8, 12]:
                        candidates.append(f"{prefix}{logic}#{n}{{{sym}}}")

            # Composition
            syms = list(vocab.symbols.keys())
            for i, a in enumerate(syms):
                for b in syms[i:]:
                    for n in [5, 8, 12]:
                        candidates.append(f"{prefix}#{n}{{{a}{b}}}")
                        if a != b:
                            candidates.append(f"{prefix}#{n}{{{b}{a}}}")
                            for na in [5, 8]:
                                for nb in [5, 8]:
                                    candidates.append(f"{prefix}#{na}{{{a}}}#{nb}{{{b}}}")

        return candidates

    # ── Search ────────────────────────────────────────────────────────────

    def compress(
        self,
        trajectories: List[List[str]],
        env_factories: List[Callable],
        vocab: Optional[Vocabulary] = None,
        verbose: bool = False,
    ) -> List[str]:
        """
        Find programs that reproduce observed trajectories.
        Returns multiple good programs (for vocabulary discovery).
        
        NO GOALS. The only signal is "does this program do what was observed?"
        """
        beam = [("~@", 0.0)]
        best_ever = beam[0]
        good_programs: List[str] = []

        for depth in range(self.max_depth):
            all_candidates = []

            for code, _ in beam:
                for expansion in self._expand(code, vocab):
                    score = self._score(expansion, trajectories, env_factories, vocab)
                    all_candidates.append((expansion, score))

            if not all_candidates:
                break

            seen: dict = {}
            for code, score in all_candidates:
                if code not in seen or seen[code] < score:
                    seen[code] = score
            ranked = sorted(seen.items(), key=lambda x: x[1], reverse=True)
            beam = ranked[: self.beam_width]

            if beam[0][1] > best_ever[1]:
                best_ever = beam[0]

            # Collect programs with high match ratio (>0.7)
            for code, score in beam[:5]:
                if score > 0.7 and code not in good_programs:
                    good_programs.append(code)

            if verbose:
                top_code, top_score = beam[0]
                tok = program_length(top_code)
                display = top_code if len(top_code) < 55 else top_code[:52] + "..."
                print(f"    depth {depth:>2} | match {top_score:.3f} | tok {tok:>3} | {display}")

            # Stop if we're matching >95% of trajectories
            if best_ever[1] > 0.95:
                if verbose:
                    print(f"    >> high match at depth {depth}")
                break

        good_programs.sort(key=lambda c: program_length(c))
        return good_programs if good_programs else [best_ever[0]]

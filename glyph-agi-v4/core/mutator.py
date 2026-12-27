"""
GlyphCode Mutator v3.0 — Compression-Aware Beam Search

Two key differences from v2:
  1. Can use evolved vocabulary symbols in expansions, not just base primitives
  2. Fitness = correctness_score + compression_bonus
     Programs that solve with fewer tokens score higher.
     This creates selection pressure toward using evolved vocabulary.
"""
from typing import List, Callable, Optional
from core.interpreter import lex, Parser, program_length
from core.executor import execute, Context
from core.vocabulary import Vocabulary


class CompressionBeamSearch:

    BASE_DIRECTIONS = ["right", "down", "up", "left"]
    BASE_SENSORS = ["free_right", "free_down", "free_up", "free_left"]

    def __init__(self, beam_width: int = 25, max_depth: int = 14):
        self.beam_width = beam_width
        self.max_depth = max_depth

    # ── Scoring ───────────────────────────────────────────────────────────

    @staticmethod
    def _run(code: str, env, vocab: Optional[Vocabulary] = None):
        ctx = Context(max_steps=200)
        try:
            tokens = lex(code)
            ast = Parser(tokens).parse()
            execute(ast, ctx, env, vocab)
        except Exception:
            pass
        return env.is_solved(), env.manhattan_to_goal(), ctx.steps

    def _score(
        self,
        code: str,
        env_factories: List[Callable],
        vocab: Optional[Vocabulary] = None,
        compression_weight: float = 2.0,
    ) -> float:
        """
        Fitness = sum_of_env_scores + compression_bonus.
        
        CRITICAL: correctness dominates. A program that solves more 
        environments ALWAYS beats one that solves fewer, regardless of 
        length. Compression only breaks ties between equally-correct programs.
        """
        env_score = 0.0
        solved_count = 0
        for f in env_factories:
            env = f()
            solved, dist, steps = self._run(code, env, vocab)
            if solved:
                env_score += 1000.0 - steps
                solved_count += 1
            else:
                env_score -= dist

        # Compression bonus is small enough to never override a solve
        # Max compression bonus ~ 50. One solve ~ 900+. So this only
        # matters when solved_count is equal between candidates.
        tok_count = program_length(code)
        compression_bonus = compression_weight * (30.0 / max(tok_count, 1))

        return env_score + compression_bonus

    # ── Expansion ─────────────────────────────────────────────────────────

    def _expand(self, code: str, vocab: Optional[Vocabulary] = None) -> List[str]:
        prefix = "~@"
        logic = code[2:] if code.startswith("~@") else code
        candidates: List[str] = []

        # 1. Append raw actions
        for d in self.BASE_DIRECTIONS:
            candidates.append(f"{prefix}{logic}*${d}")

        # 2. Append conditionals
        for sensor in self.BASE_SENSORS:
            direction = sensor.split("_")[1]
            candidates.append(f"{prefix}{logic}?{sensor}{{*${direction}}}")

        # 3. Conditional with else
        for sensor in self.BASE_SENSORS:
            direction = sensor.split("_")[1]
            for alt in self.BASE_DIRECTIONS:
                if alt != direction:
                    candidates.append(
                        f"{prefix}{logic}?{sensor}{{*${direction}}}|{{*${alt}}}"
                    )

        # 4. Nested conditionals — all major priority orderings
        NESTED_PATTERNS = [
            # East-biased: right > down > up
            "?free_right{*$right}|{?free_down{*$down}|{*$up}}",
            # South-biased: down > right > up
            "?free_down{*$down}|{?free_right{*$right}|{*$up}}",
            # West-biased: left > down > up
            "?free_left{*$left}|{?free_down{*$down}|{*$up}}",
            # West-biased: left > up > down
            "?free_left{*$left}|{?free_up{*$up}|{*$down}}",
            # South-biased: down > left > right
            "?free_down{*$down}|{?free_left{*$left}|{*$right}}",
        ]
        for pat in NESTED_PATTERNS:
            candidates.append(f"{prefix}{logic}{pat}")

        # 5. Wrap in loops
        if logic and not logic.startswith("#"):
            for n in [3, 5, 8, 12, 15, 20]:
                candidates.append(f"{prefix}#{n}{{{logic}}}")

        if logic.startswith("#") and "{" in logic:
            brace_start = logic.index("{")
            inner = logic[brace_start:]
            for n in [3, 5, 8, 12, 15, 20, 25]:
                candidates.append(f"{prefix}#{n}{inner}")

        # 6. THE KEY INNOVATION: use evolved vocabulary symbols
        if vocab:
            for symbol_name in vocab.symbols:
                # Append a single evolved symbol
                candidates.append(f"{prefix}{logic}{symbol_name}")
                # Wrap in a loop using the evolved symbol
                for n in [5, 8, 12, 15, 20]:
                    candidates.append(f"{prefix}#{n}{{{symbol_name}}}")

                # SEQUENTIAL PHASE: current logic THEN a looped symbol
                # This enables "do east-nav phase, then do west-nav phase"
                if logic:
                    for n in [5, 8, 12, 15]:
                        candidates.append(f"{prefix}{logic}#{n}{{{symbol_name}}}")

                # Use evolved symbol inside a conditional
                for sensor in self.BASE_SENSORS:
                    candidates.append(
                        f"{prefix}{logic}?{sensor}{{{symbol_name}}}"
                    )

            # 7. COMPOSITION: combine TWO vocabulary symbols
            sym_names = list(vocab.symbols.keys())
            for i, a in enumerate(sym_names):
                for b in sym_names[i:]:
                    # Alternating: do A then B each iteration
                    for n in [5, 8, 12, 15, 20]:
                        candidates.append(f"{prefix}#{n}{{{a}{b}}}")
                        if a != b:
                            candidates.append(f"{prefix}#{n}{{{b}{a}}}")

                    # Sequential phases: loop A then loop B
                    if a != b:
                        for na in [5, 8, 12]:
                            for nb in [5, 8, 12]:
                                candidates.append(
                                    f"{prefix}#{na}{{{a}}}#{nb}{{{b}}}"
                                )
                                candidates.append(
                                    f"{prefix}#{nb}{{{b}}}#{na}{{{a}}}"
                                )

                    # Conditional composition
                    for sensor in self.BASE_SENSORS:
                        candidates.append(
                            f"{prefix}{logic}?{sensor}{{{a}}}|{{{b}}}"
                        )

        return candidates

    # ── Search ────────────────────────────────────────────────────────────

    def search(
        self,
        env_factories: List[Callable],
        vocab: Optional[Vocabulary] = None,
        seed: str = "~@",
        verbose: bool = True,
        compression_weight: float = 2.0,
    ) -> List[str]:
        """
        Returns a list of top solutions (not just the best one).
        The vocabulary evolution needs multiple solutions to find patterns.
        """
        beam = [(seed, self._score(seed, env_factories, vocab, compression_weight))]
        best_ever = beam[0]
        solve_threshold = len(env_factories) * 900
        all_good_solutions: List[str] = []

        for depth in range(self.max_depth):
            all_candidates = []

            for code, _ in beam:
                for expansion in self._expand(code, vocab):
                    score = self._score(
                        expansion, env_factories, vocab, compression_weight
                    )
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

            # Collect all solutions that clear the solve threshold
            for code, score in beam:
                if score >= solve_threshold and code not in all_good_solutions:
                    all_good_solutions.append(code)

            if verbose:
                top_code, top_score = beam[0]
                tok_count = program_length(top_code)
                display = top_code if len(top_code) < 60 else top_code[:57] + "..."
                print(
                    f"  depth {depth:>2} | score {top_score:>8.1f} "
                    f"| tokens {tok_count:>3} | {display}"
                )

            if best_ever[1] >= solve_threshold:
                if verbose:
                    print(f"  >> solved at depth {depth}")
                # Continue a bit more to find compressed variants
                if depth > 2 or len(all_good_solutions) >= 5:
                    break

        # Sort solutions by compression (shortest first)
        # But only include solutions that actually solve all environments
        verified_solutions = []
        for code in all_good_solutions:
            all_solved = True
            for f in env_factories:
                env = f()
                solved, _, _ = self._run(code, env, vocab)
                if not solved:
                    all_solved = False
                    break
            if all_solved:
                verified_solutions.append(code)

        verified_solutions.sort(key=lambda c: program_length(c))
        return verified_solutions if verified_solutions else [best_ever[0]]

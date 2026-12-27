"""
GlyphCode Mutator v5.0 — Schema-Aware Beam Search

Can search using:
  1. Domain-specific primitives (sensors/actions from the binding)
  2. Bound schemas (abstract patterns filled with domain-specific names)
"""
from typing import List, Callable, Optional
from core.interpreter import lex, Parser, program_length
from core.executor import execute, Context
from core.schema_vocab import SchemaVocabulary, Binding


class SchemaBeamSearch:

    def __init__(self, beam_width: int = 25, max_depth: int = 14):
        self.beam_width = beam_width
        self.max_depth = max_depth

    @staticmethod
    def _run(code, env, max_steps=200):
        ctx = Context(max_steps=max_steps)
        try:
            tokens = lex(code)
            ast = Parser(tokens).parse()
            execute(ast, ctx, env)
        except Exception:
            pass
        return env.is_solved(), env.manhattan_to_goal(), ctx.steps

    def _score(self, code, env_factories, compression_weight=1.0):
        score = 0.0
        for f in env_factories:
            env = f()
            solved, dist, steps = self._run(code, env)
            if solved:
                score += 1000.0 - steps
            else:
                score -= dist
        tok = program_length(code)
        score += compression_weight * (30.0 / max(tok, 1))
        return score

    def _expand(
        self,
        code: str,
        binding: Binding,
        schema_vocab: Optional[SchemaVocabulary] = None,
    ) -> List[str]:
        prefix = "~@"
        logic = code[2:] if code.startswith("~@") else code
        candidates: List[str] = []

        # Get domain-specific sensors and actions from the binding
        sensors = list(binding.sensors.values())
        actions = list(binding.actions.values())

        # 1. Raw actions
        for a in actions:
            candidates.append(f"{prefix}{logic}*${a}")

        # 2. Conditionals
        for s in sensors:
            a_match = actions[sensors.index(s)] if sensors.index(s) < len(actions) else actions[0]
            candidates.append(f"{prefix}{logic}?{s}{{*${a_match}}}")
            for a in actions:
                if a != a_match:
                    candidates.append(f"{prefix}{logic}?{s}{{*${a_match}}}|{{*${a}}}")

        # 3. Nested conditionals (all permutations of top-3 sensors/actions)
        if len(sensors) >= 3 and len(actions) >= 3:
            for i in range(min(3, len(sensors))):
                for j in range(min(3, len(sensors))):
                    if i != j:
                        k = [x for x in range(min(3, len(actions))) if x != i and x != j]
                        if k:
                            candidates.append(
                                f"{prefix}{logic}?{sensors[i]}{{*${actions[i]}}}|{{?{sensors[j]}{{*${actions[j]}}}|{{*${actions[k[0]]}}}}}"
                            )

        # 4. Loops
        if logic and not logic.startswith("#"):
            for n in [3, 5, 8, 12, 15, 20]:
                candidates.append(f"{prefix}#{n}{{{logic}}}")

        if logic.startswith("#") and "{" in logic:
            brace = logic.index("{")
            inner = logic[brace:]
            for n in [3, 5, 8, 12, 15, 20, 25]:
                candidates.append(f"{prefix}#{n}{inner}")

        # 5. SCHEMA EXPANSION: bind schemas and use as building blocks
        if schema_vocab:
            for name, schema in schema_vocab.schemas.items():
                bound = schema.bind(binding)
                # Check that binding produced valid code (no unbound slots)
                if not binding.has_unbound(bound):
                    # Use bound schema directly
                    candidates.append(f"{prefix}{logic}{bound}")
                    # Loop the bound schema
                    for n in [5, 8, 12, 15, 20]:
                        candidates.append(f"{prefix}#{n}{{{bound}}}")
                    # Current logic then looped schema
                    if logic:
                        for n in [5, 8, 12]:
                            candidates.append(f"{prefix}{logic}#{n}{{{bound}}}")

        return candidates

    def search(
        self,
        env_factories: List[Callable],
        binding: Binding,
        schema_vocab: Optional[SchemaVocabulary] = None,
        seed: str = "~@",
        verbose: bool = True,
        compression_weight: float = 1.0,
    ) -> List[str]:
        beam = [(seed, self._score(seed, env_factories, compression_weight))]
        best_ever = beam[0]
        solve_threshold = len(env_factories) * 900
        good: List[str] = []

        for depth in range(self.max_depth):
            all_cands = []
            for code, _ in beam:
                for exp in self._expand(code, binding, schema_vocab):
                    s = self._score(exp, env_factories, compression_weight)
                    all_cands.append((exp, s))

            if not all_cands:
                break

            seen = {}
            for c, s in all_cands:
                if c not in seen or seen[c] < s:
                    seen[c] = s
            ranked = sorted(seen.items(), key=lambda x: x[1], reverse=True)
            beam = ranked[:self.beam_width]

            if beam[0][1] > best_ever[1]:
                best_ever = beam[0]

            for c, s in beam:
                if s >= solve_threshold and c not in good:
                    good.append(c)

            if verbose:
                tc, ts = beam[0]
                d = tc if len(tc) < 55 else tc[:52] + "..."
                print(f"  depth {depth:>2} | score {ts:>8.1f} | tok {program_length(tc):>3} | {d}")

            if best_ever[1] >= solve_threshold:
                if verbose:
                    print(f"  >> solved at depth {depth}")
                if depth > 1 or len(good) >= 3:
                    break

        # Verify good solutions
        verified = []
        for c in good:
            all_ok = True
            for f in env_factories:
                env = f()
                ok, _, _ = self._run(c, env)
                if not ok:
                    all_ok = False
                    break
            if all_ok:
                verified.append(c)

        verified.sort(key=lambda c: program_length(c))
        return verified if verified else [best_ever[0]]

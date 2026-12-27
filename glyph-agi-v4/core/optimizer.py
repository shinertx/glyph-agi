"""
GlyphCode Optimizer v3.0 — Promotion Gate
Cross-validates programs against environment sets.
"""
from typing import List, Optional
from core.interpreter import lex, Parser, program_length
from core.executor import execute, Context
from core.vocabulary import Vocabulary


class PromotionGate:
    def __init__(self, env_factories: List):
        self.env_factories = env_factories

    def verify(
        self,
        code: str,
        vocab: Optional[Vocabulary] = None,
        verbose: bool = False,
    ) -> bool:
        successes = 0
        for i, factory in enumerate(self.env_factories):
            env = factory()
            ctx = Context()
            try:
                tokens = lex(code)
                ast = Parser(tokens).parse()
                execute(ast, ctx, env, vocab)
                if env.is_solved():
                    successes += 1
                    if verbose:
                        print(f"    env {i}: PASS ({ctx.steps} steps)")
                elif verbose:
                    print(f"    env {i}: FAIL — ended at {env.pos}")
            except Exception as e:
                if verbose:
                    print(f"    env {i}: CRASH — {e}")
        return successes == len(self.env_factories)

    def score(
        self, code: str, vocab: Optional[Vocabulary] = None
    ) -> float:
        """Fraction of environments solved."""
        solved = 0
        for factory in self.env_factories:
            env = factory()
            ctx = Context()
            try:
                tokens = lex(code)
                ast = Parser(tokens).parse()
                execute(ast, ctx, env, vocab)
                if env.is_solved():
                    solved += 1
            except Exception:
                pass
        return solved / max(len(self.env_factories), 1)

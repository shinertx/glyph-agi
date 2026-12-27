"""
GlyphCode Executor v3.0
Executes ASTs including evolved vocabulary nodes.
When it hits an EVOLVED node, it expands it via the Vocabulary and
recursively executes the result. Step limit prevents runaway.
"""
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class Diagnostic(Exception):
    error_type: str
    offending_node: str
    context: Dict[str, Any]


class Context:
    def __init__(self, max_steps: int = 500):
        self.logs: list = []
        self.steps: int = 0
        self.max_steps: int = max_steps


def execute(node, ctx: Context, env, vocab=None):
    """
    Walk the AST and execute.
    `vocab` is a Vocabulary instance for expanding evolved symbols.
    """
    ctx.steps += 1
    if ctx.steps > ctx.max_steps:
        raise Diagnostic("MAX_STEPS", "overflow", {"pos": list(env.pos)})

    try:
        if node.type in ("PROGRAM", "BLOCK"):
            for child in node.children:
                execute(child, ctx, env, vocab)
                if env.is_solved():
                    return

        elif node.type == "ACTION":
            env.act(node.value)
            ctx.logs.append(("ACT", node.value, list(env.pos)))

        elif node.type == "COND":
            result = env.sense(node.value)
            if result and len(node.children) > 0:
                execute(node.children[0], ctx, env, vocab)
            elif not result and len(node.children) > 1:
                execute(node.children[1], ctx, env, vocab)

        elif node.type == "LOOP":
            count = int(node.value)
            for _ in range(count):
                for child in node.children:
                    execute(child, ctx, env, vocab)
                if env.is_solved():
                    break

        elif node.type == "EVOLVED":
            if vocab is None:
                raise Diagnostic("NO_VOCAB", node.value, {"pos": list(env.pos)})
            expanded_code = vocab.expand_symbol(node.value)
            if expanded_code is None:
                raise Diagnostic("UNKNOWN_SYMBOL", node.value, {"pos": list(env.pos)})
            # Parse and execute the expanded form
            from core.interpreter import lex, Parser
            sub_ast = Parser(lex(expanded_code)).parse()
            execute(sub_ast, ctx, env, vocab)

        elif node.type in ("INIT", "AGENT", "GOAL", "SCALAR", "NOP", "SYMBOL"):
            pass

    except Diagnostic:
        raise
    except Exception as e:
        raise Diagnostic(
            error_type=str(e),
            offending_node=node.value or "unknown",
            context={"pos": list(env.pos)},
        )

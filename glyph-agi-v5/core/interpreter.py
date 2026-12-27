"""
GlyphCode Interpreter v3.0
The language has two layers:
  1. Base primitives: actions, conditionals, loops (fixed, designed by us)
  2. Evolved vocabulary: symbols discovered through compression pressure

The interpreter doesn't know what evolved symbols "mean" — it just expands
them through the Vocabulary and executes the result. But the key property is
that programs USING evolved symbols are SHORTER, and shortness is rewarded.
"""
import re
from dataclasses import dataclass, field
from typing import List, Any, Dict


@dataclass
class Token:
    type: str
    value: str


@dataclass
class Node:
    type: str
    value: Any = None
    children: List["Node"] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


# ── Lexer ─────────────────────────────────────────────────────────────────

# Matches evolved glyphs (&v0, &v12), conditionals (?sensor), braces, etc.
TOKEN_RE = re.compile(
    r"(\?[a-zA-Z_][a-zA-Z0-9_]*|~|@|#\d+|\*|\$[a-zA-Z_][a-zA-Z0-9_]*|\^\w+|&v\d+|>|\{|\}|\|)"
)


def lex(code: str) -> List[Token]:
    raw = TOKEN_RE.findall(code)
    tokens: List[Token] = []
    for t in raw:
        if t.startswith("?"):
            tokens.append(Token("COND", t[1:]))
        elif t.startswith("#"):
            tokens.append(Token("SCALAR", t[1:]))
        elif t.startswith("$"):
            tokens.append(Token("VALUE", t[1:]))
        elif t.startswith("^"):
            tokens.append(Token("MOD", t[1:]))
        elif t.startswith("&v"):
            tokens.append(Token("EVOLVED", t))
        elif t == "{":
            tokens.append(Token("LBRACE", t))
        elif t == "}":
            tokens.append(Token("RBRACE", t))
        elif t == "|":
            tokens.append(Token("ELSE", t))
        elif t == "~":
            tokens.append(Token("INIT", t))
        elif t == "@":
            tokens.append(Token("AGENT", t))
        elif t == "*":
            tokens.append(Token("ACTION", t))
        elif t == ">":
            tokens.append(Token("GOAL", t))
        else:
            tokens.append(Token("SYMBOL", t))
    return tokens


# ── Parser ────────────────────────────────────────────────────────────────

class Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def consume(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect(self, t: str):
        tok = self.consume()
        if tok is None or tok.type != t:
            raise SyntaxError(f"Expected {t}, got {tok}")
        return tok

    def block(self) -> Node:
        self.expect("LBRACE")
        node = Node("BLOCK")
        while self.peek() and self.peek().type != "RBRACE":
            node.children.append(self.expr())
        self.expect("RBRACE")
        return node

    def expr(self) -> Node:
        tok = self.consume()
        if tok is None:
            return Node("NOP")

        # Conditional: ?sensor{then}|{else}
        if tok.type == "COND":
            node = Node("COND", value=tok.value)
            node.children.append(self.block())
            if self.peek() and self.peek().type == "ELSE":
                self.consume()
                node.children.append(self.block())
            return node

        # Loop: #N{body}
        if tok.type == "SCALAR":
            if self.peek() and self.peek().type == "LBRACE":
                body = self.block()
                return Node("LOOP", value=int(tok.value), children=[body])
            return Node("SCALAR", value=tok.value)

        # Action: *$verb
        if tok.type == "ACTION":
            verb = self.consume()
            return Node("ACTION", value=verb.value if verb else "nop")

        # Evolved vocabulary reference
        if tok.type == "EVOLVED":
            return Node("EVOLVED", value=tok.value)

        return Node(tok.type.upper(), value=tok.value)

    def parse(self) -> Node:
        root = Node("PROGRAM")
        while self.peek():
            root.children.append(self.expr())
        return root


# ── Utility ───────────────────────────────────────────────────────────────

def program_length(code: str) -> int:
    """
    The 'size' of a program in tokens. This is what compression pressure
    optimises against. Evolved symbols count as 1 token each — that's
    the whole point. A shorter token count means better compression.
    """
    return len(lex(code))

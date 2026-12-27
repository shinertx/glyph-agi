"""
GlyphCode Vocabulary v3.0 — Language Evolution Engine

This is the novel component. Instead of searching for programs in a fixed
language, this evolves the language itself under compression pressure.

The loop:
  1. Solver finds programs that work (in current vocabulary)
  2. Vocabulary scans those programs for recurring subprograms
  3. Most frequent subprograms become new vocabulary entries
  4. Solver re-runs with expanded vocabulary
  5. If the new vocabulary leads to shorter programs → vocabulary is retained
  6. If not → vocabulary entry is pruned (it didn't capture real structure)

The key insight: a vocabulary entry that compresses solutions across
MULTIPLE DOMAINS captured something real about the problem structure.
One that only helps in one domain is overfitting.
"""
from collections import Counter
from typing import Dict, List, Optional, Tuple
from core.interpreter import lex, program_length


class Vocabulary:
    def __init__(self):
        self.symbols: Dict[str, str] = {}  # &v0 -> expansion code
        self.origins: Dict[str, str] = {}  # &v0 -> which domain it was discovered in
        self.usage_stats: Dict[str, Dict[str, int]] = {}  # &v0 -> {domain: times_used}
        self._next_id = 0

    def add_symbol(self, expansion: str, origin_domain: str = "unknown") -> str:
        """Register a new evolved symbol. Returns its name."""
        # Don't add duplicates
        for name, existing in self.symbols.items():
            if existing == expansion:
                return name

        name = f"&v{self._next_id}"
        self._next_id += 1
        self.symbols[name] = expansion
        self.origins[name] = origin_domain
        self.usage_stats[name] = {}
        return name

    def expand_symbol(self, name: str) -> Optional[str]:
        """Get the primitive expansion of a symbol."""
        return self.symbols.get(name)

    def expand_full(self, code: str) -> str:
        """Recursively expand all evolved symbols to base primitives."""
        expanded = code
        for _ in range(20):  # bounded recursion
            changed = False
            for name, logic in self.symbols.items():
                if name in expanded:
                    expanded = expanded.replace(name, logic)
                    changed = True
            if not changed:
                break
        return expanded

    def record_usage(self, symbol_name: str, domain: str):
        """Track that a symbol was used in a solution for a domain."""
        if symbol_name in self.usage_stats:
            self.usage_stats[symbol_name][domain] = (
                self.usage_stats[symbol_name].get(domain, 0) + 1
            )

    def compression_ratio(self, code: str) -> float:
        """
        How much shorter is the code WITH vocabulary vs fully expanded?
        Ratio > 1.0 means vocabulary is helping.
        """
        compressed_len = program_length(code)
        expanded_len = program_length(self.expand_full(code))
        if compressed_len == 0:
            return 1.0
        return expanded_len / compressed_len

    # ── Vocabulary Discovery ──────────────────────────────────────────────

    def discover_subprograms(
        self, solutions: List[str], min_freq: int = 2, min_tokens: int = 3
    ) -> List[Tuple[str, int]]:
        """
        Find recurring substrings across solutions that are worth compressing.
        Returns list of (subprogram, frequency) sorted by compression value.

        'Compression value' = frequency × token_length. A subprogram that
        appears 5 times and is 4 tokens long saves 5×3=15 tokens if compressed
        to a single symbol.
        """
        # Extract syntactically valid subprograms from solutions
        all_fragments: Counter = Counter()

        for sol in solutions:
            logic = sol.replace("~@", "").replace("~", "").replace("@", "")
            if not logic:
                continue
            # Extract valid subprograms at the AST level
            valid = self._extract_valid_subprograms(logic)
            for frag in valid:
                if program_length(frag) >= min_tokens:
                    all_fragments[frag] += 1

        # Filter by minimum frequency and sort by compression value
        candidates = []
        for fragment, freq in all_fragments.items():
            if freq >= min_freq:
                tok_len = program_length(fragment)
                # Compression value: each occurrence saves (tok_len - 1) tokens
                # (the symbol itself costs 1 token)
                value = freq * (tok_len - 1)
                candidates.append((fragment, freq, value))

        candidates.sort(key=lambda x: x[2], reverse=True)
        return [(frag, freq) for frag, freq, _ in candidates]

    def _extract_valid_subprograms(self, code: str) -> List[str]:
        """
        Parse the code, walk the AST, and serialise each subtree.
        Every subtree is a syntactically valid subprogram.
        """
        try:
            from core.interpreter import Parser
            tokens = lex(code)
            ast = Parser(tokens).parse()
        except Exception:
            return []

        fragments: List[str] = []
        self._walk_ast(ast, fragments)
        return fragments

    def _walk_ast(self, node, out: List[str]):
        """Recursively collect serialised subtrees."""
        serialised = self._serialise_node(node)
        if serialised and node.type not in ("PROGRAM", "NOP", "INIT", "AGENT"):
            out.append(serialised)
        for child in node.children:
            self._walk_ast(child, out)

    def _serialise_node(self, node) -> str:
        """Convert an AST node back to glyph code."""
        if node.type == "ACTION":
            return f"*${node.value}"
        elif node.type == "COND":
            s = f"?{node.value}{{{self._serialise_children(node.children[0])}}}"
            if len(node.children) > 1:
                s += f"|{{{self._serialise_children(node.children[1])}}}"
            return s
        elif node.type == "LOOP":
            body = self._serialise_children(node.children[0]) if node.children else ""
            return f"#{node.value}{{{body}}}"
        elif node.type == "BLOCK":
            return self._serialise_children(node)
        elif node.type == "EVOLVED":
            return node.value
        elif node.type == "PROGRAM":
            return self._serialise_children(node)
        return ""

    def _serialise_children(self, node) -> str:
        """Serialise all children of a node."""
        return "".join(self._serialise_node(c) for c in node.children)

    def evolve(
        self,
        solutions: List[str],
        domain: str,
        max_new: int = 3,
        min_freq: int = 2,
    ) -> List[str]:
        """
        Analyse a corpus of solutions, discover recurring subprograms,
        and add the best ones to the vocabulary.
        Returns list of new symbol names created.
        """
        candidates = self.discover_subprograms(solutions, min_freq=min_freq)
        new_symbols = []

        for fragment, freq in candidates[:max_new]:
            # Don't compress things that are already just a single evolved symbol
            if fragment.startswith("&v") and program_length(fragment) == 1:
                continue
            name = self.add_symbol(fragment, origin_domain=domain)
            new_symbols.append(name)

        return new_symbols

    # ── Transfer Analysis ─────────────────────────────────────────────────

    def transfer_report(self) -> str:
        """Which symbols transfer across domains? That's the real test."""
        lines = ["\n── Vocabulary Transfer Report ──"]
        for name, expansion in self.symbols.items():
            origin = self.origins.get(name, "?")
            usage = self.usage_stats.get(name, {})
            domains_used = list(usage.keys())
            transfers = [d for d in domains_used if d != origin]

            display = expansion if len(expansion) < 50 else expansion[:47] + "..."
            status = "TRANSFERS" if transfers else "domain-specific"
            lines.append(f"  {name} ({status})")
            lines.append(f"    expansion: {display}")
            lines.append(f"    origin: {origin}")
            if domains_used:
                lines.append(f"    used in: {', '.join(domains_used)}")
            lines.append(f"    compression: {program_length(expansion)} tokens → 1")

        return "\n".join(lines)

    def catalog(self) -> str:
        lines = [f"Vocabulary ({len(self.symbols)} evolved symbols):"]
        for name, expansion in self.symbols.items():
            display = expansion if len(expansion) < 55 else expansion[:52] + "..."
            lines.append(f"  {name} → {display}")
        return "\n".join(lines)

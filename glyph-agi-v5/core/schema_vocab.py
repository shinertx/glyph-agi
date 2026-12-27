"""
GlyphCode Schema Vocabulary v5.0 — Abstract Pattern Transfer

The key problem: vocabulary like ?free_right{*$right} contains literal
sensor names. It can't run in a domain without 'free_right'. Transfer
across different sensing APIs is impossible with literal vocabulary.

The solution: SCHEMA vocabulary. Instead of storing literal programs,
store patterns with numbered slots:

    ?%s0{*$%a0}|{?%s1{*$%a1}|{*$%a2}}

A Binding maps slots to domain-specific names:
    Grid:    {s0: "free_right", s1: "free_down", a0: "right", a1: "down", a2: "up"}
    Descent: {s0: "gap_below",  s1: "floor_right", a0: "drop", a1: "slide_right", a2: "slide_left"}

The SAME schema, applied with DIFFERENT bindings, produces valid programs
for structurally different domains. If a schema evolved from grid worlds
works in descent worlds (via binding), the compression captured abstract
structure — not implementation patterns.

This is the experiment that breaks the shared-API objection.
"""
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple
from core.interpreter import lex, program_length


# Slot patterns: _s0, _s1 for sensors; _a0, _a1 for actions
# These use underscore prefix to be valid in the existing grammar
# (?_s0 parses as COND, *$_a0 parses as ACTION+VALUE)
SLOT_RE = re.compile(r"_[sa]\d+")


class Binding:
    """Maps schema slots to domain-specific sensor/action names."""

    def __init__(self, name: str, sensors: Dict[str, str], actions: Dict[str, str]):
        self.name = name
        self.sensors = sensors  # {"_s0": "free_right", "_s1": "free_down", ...}
        self.actions = actions  # {"_a0": "right", "_a1": "down", ...}

    def apply(self, schema_code: str) -> str:
        """Fill a schema's slots with domain-specific names."""
        result = schema_code
        for slot, name in self.sensors.items():
            result = result.replace(slot, name)
        for slot, name in self.actions.items():
            result = result.replace(slot, name)
        return result

    def has_unbound(self, code: str) -> bool:
        """Check if any slots remain unfilled."""
        return bool(SLOT_RE.search(code))

    def __repr__(self):
        return f"Binding({self.name})"


class Schema:
    """A reusable program pattern with bindable slots."""

    def __init__(self, pattern: str, arity: int, origin: str = "unknown"):
        self.pattern = pattern      # e.g. "?%s0{*$%a0}|{?%s1{*$%a1}|{*$%a2}}"
        self.arity = arity          # number of unique slots
        self.origin = origin        # which domain it was discovered in
        self.usage: Dict[str, int] = {}  # domain -> times_used

    def bind(self, binding: Binding) -> str:
        """Produce executable code by filling slots."""
        return binding.apply(self.pattern)

    def slots(self) -> List[str]:
        return sorted(set(SLOT_RE.findall(self.pattern)))

    def __repr__(self):
        display = self.pattern if len(self.pattern) < 50 else self.pattern[:47] + "..."
        return f"Schema({display})"


class SchemaVocabulary:
    """
    Evolves abstract schemas from domain-specific solutions.
    
    The process:
    1. Solve problems in Domain A → get literal programs
    2. Extract schemas by ABSTRACTING sensor/action names to slots
    3. Store schemas with their slot structure
    4. Apply schemas to Domain B via a different Binding
    5. If schemas help in Domain B: abstract transfer demonstrated
    """

    def __init__(self):
        self.schemas: Dict[str, Schema] = {}  # &s0 -> Schema
        self._next_id = 0

    def add_schema(self, pattern: str, origin: str = "unknown") -> str:
        """Register a new schema. Returns its name."""
        # Dedup
        for name, existing in self.schemas.items():
            if existing.pattern == pattern:
                return name

        arity = len(set(SLOT_RE.findall(pattern)))
        name = f"&s{self._next_id}"
        self._next_id += 1
        self.schemas[name] = Schema(pattern, arity, origin)
        return name

    def expand(self, code: str, binding: Binding) -> str:
        """Expand schema references and bind to domain-specific names."""
        expanded = code
        for _ in range(10):
            changed = False
            for name, schema in self.schemas.items():
                if name in expanded:
                    bound = schema.bind(binding)
                    expanded = expanded.replace(name, bound)
                    changed = True
            if not changed:
                break
        return expanded

    def record_usage(self, schema_name: str, domain: str):
        if schema_name in self.schemas:
            self.schemas[schema_name].usage[domain] = (
                self.schemas[schema_name].usage.get(domain, 0) + 1
            )

    # ── Schema Discovery ──────────────────────────────────────────────────

    def extract_schemas(
        self,
        solutions: List[str],
        binding: Binding,
        domain: str,
        max_new: int = 5,
    ) -> List[str]:
        """
        Take domain-specific solutions, abstract them into schemas by
        replacing sensor/action names with slots, and register the schemas.
        
        This is where literal programs become abstract patterns.
        """
        # Invert the binding: sensor_name -> slot, action_name -> slot
        inv_sensors = {v: k for k, v in binding.sensors.items()}
        inv_actions = {v: k for k, v in binding.actions.items()}

        # Collect all abstracted subprograms
        fragments: Counter = Counter()

        for sol in solutions:
            logic = sol.replace("~@", "").replace("~", "").replace("@", "")
            if not logic:
                continue

            # Abstract: replace domain names with slots
            abstracted = logic
            # Sort by length descending to avoid partial replacements
            for name in sorted(inv_sensors, key=len, reverse=True):
                abstracted = abstracted.replace(name, inv_sensors[name])
            for name in sorted(inv_actions, key=len, reverse=True):
                abstracted = abstracted.replace(name, inv_actions[name])

            # Extract valid subprograms from the abstracted code
            subprogs = self._extract_subprograms(abstracted)
            for frag in subprogs:
                # Only keep fragments that actually have slots
                if SLOT_RE.search(frag):
                    fragments[frag] += 1

        # Register the most common schemas
        new_schemas = []
        ranked = fragments.most_common(max_new * 2)

        for pattern, freq in ranked:
            if len(new_schemas) >= max_new:
                break
            if freq >= 1 and len(pattern) > 5:
                name = self.add_schema(pattern, origin=domain)
                new_schemas.append(name)

        return new_schemas

    def _extract_subprograms(self, code: str) -> List[str]:
        """Extract syntactically valid subprograms from abstracted code."""
        try:
            from core.interpreter import Parser
            tokens = lex(code)
            ast = Parser(tokens).parse()
        except Exception:
            # If abstracted code doesn't parse cleanly, extract manually
            return self._manual_extract(code)

        fragments: List[str] = []
        self._walk(ast, fragments)
        return fragments

    def _walk(self, node, out):
        serialised = self._serialise(node)
        if serialised and node.type not in ("PROGRAM", "NOP", "INIT", "AGENT"):
            out.append(serialised)
        for child in node.children:
            self._walk(child, out)

    def _serialise(self, node) -> str:
        if node.type == "ACTION":
            return f"*${node.value}"
        elif node.type == "COND":
            s = f"?{node.value}{{{self._ser_kids(node.children[0])}}}"
            if len(node.children) > 1:
                s += f"|{{{self._ser_kids(node.children[1])}}}"
            return s
        elif node.type == "LOOP":
            body = self._ser_kids(node.children[0]) if node.children else ""
            return f"#{node.value}{{{body}}}"
        elif node.type == "BLOCK":
            return self._ser_kids(node)
        elif node.type == "PROGRAM":
            return self._ser_kids(node)
        return ""

    def _ser_kids(self, node) -> str:
        return "".join(self._serialise(c) for c in node.children)

    def _manual_extract(self, code: str) -> List[str]:
        """Fallback: extract conditional blocks via regex."""
        fragments = []
        # Find ?...{...}|{...} patterns
        cond_re = re.compile(r"\?[%\w]+\{[^}]*\}(?:\|\{[^}]*\})?")
        for m in cond_re.finditer(code):
            fragments.append(m.group())
        # Also add the whole thing if it has slots
        if SLOT_RE.search(code):
            fragments.append(code)
        return fragments

    # ── Reporting ─────────────────────────────────────────────────────────

    def catalog(self) -> str:
        lines = [f"Schema Vocabulary ({len(self.schemas)} schemas):"]
        for name, schema in self.schemas.items():
            display = schema.pattern if len(schema.pattern) < 55 else schema.pattern[:52] + "..."
            lines.append(f"  {name} → {display}")
            lines.append(f"       slots: {schema.slots()}  origin: {schema.origin}")
        return "\n".join(lines)

    def transfer_report(self) -> str:
        lines = ["\n── Schema Transfer Report ──"]
        for name, schema in self.schemas.items():
            domains_used = list(schema.usage.keys())
            non_origin = [d for d in domains_used if d != schema.origin]
            status = "TRANSFERS" if non_origin else "domain-specific"
            
            display = schema.pattern if len(schema.pattern) < 50 else schema.pattern[:47] + "..."
            lines.append(f"  {name} ({status})")
            lines.append(f"    pattern: {display}")
            lines.append(f"    origin: {schema.origin}")
            lines.append(f"    slots: {schema.slots()}")
            if domains_used:
                lines.append(f"    used in: {', '.join(domains_used)}")
        return "\n".join(lines)

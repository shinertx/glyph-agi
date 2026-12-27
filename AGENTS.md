# AGENTS.md

<!-- CODEX_PROJECT_ROUTER_POINTER_START -->
## Project Router

- This is project-local instruction scope. Read `/Users/benjijmac/WORKSPACE_INDEX.md` for global operating rules before substantive project work.
- Project routing lives in `/Users/benjijmac/workspace-audits/PROJECT_REGISTRY.json`; the readable map is `/Users/benjijmac/workspace-audits/PROJECT_CONVERSATION_MAP.md`.
- This file only adds local repo/workspace instructions. More specific local instructions still win inside this folder.
- Do not create competing project maps or move/delete folders from this local adapter.
<!-- CODEX_PROJECT_ROUTER_POINTER_END -->
## Project

GlyphCode — symbolic program synthesis under compression pressure. AGI research, not a product.

## Structure

```text
glyph-agi/
├── core/
│   ├── interpreter.py   # Lexer/Parser: conditionals ?sensor{then}|{else}, loops #N{body}, evolved symbols &vN
│   ├── executor.py      # AST walker. Stops on goal. Expands evolved symbols via Vocabulary.
│   ├── vocabulary.py    # Language evolution engine. Discovers subprograms, compresses to new symbols.
│   ├── compressor.py    # Goal-free trajectory compression. Fits programs to observed behavior.
│   ├── mutator.py       # Beam search over program space. Compression-aware scoring.
│   └── optimizer.py     # Promotion gate. Cross-validates against held-out environments.
├── envs/
│   └── worlds.py        # Grid world generator + World class (sense/act/is_solved)
└── main.py
glyph-agi-v6/
└── main.py               # Attempt-based contrastive compression: failed/successful strategies -> reusable action symbols
glyph-agi-v7/
├── main.py                         # Goal-free MDL vocabulary + blind-transfer firewall
├── schema_transfer.py              # Disjoint-role relational schema experiment
├── BLIND_TRANSFER_EXPERIMENT.md
└── SCHEMA_TRANSFER_EXPERIMENT.md
```

## Run

```bash
python main.py
```

No dependencies. Stdlib only.

## Core thesis

Intelligence = compression. Search for languages, not programs. Vocabulary evolves under compression pressure. Symbols that compress across domains captured real structure. Goals are unnecessary scaffolding — compression of raw observation discovers task-relevant structure (v4 result).

## Final Goal

Turn GlyphCode into a small, rigorous research system that can prove or falsify whether an agent can invent reusable action language by compressing raw experience without goals, rewards, or task labels.

The final goal is not to make a better-looking demo or claim AGI. The final goal is a reproducible evidence base showing whether symbols learned from unlabeled observations and action transitions can improve future search and transfer across genuinely different domains without relying on shared API names, hand-authored semantic bindings, or hidden goal-specific scaffolding. Goal-directed tasks may be used only as frozen downstream probes of usefulness, not as inputs to vocabulary learning.

Success means one of two honest outcomes:

- Strong positive result: learned symbolic abstractions transfer across structurally different worlds, beat strong baselines, reduce program/search complexity, and survive held-out tests without hidden hand wiring.
- Strong negative result: transfer collapses under harder controls, and the project clearly identifies which assumption failed.

Codex should optimize for that final evidence standard at all times. Each experiment should either remove a crutch, add a baseline, improve measurement, or clarify a failure mode.

## Research Operating Goal

Codex should act as a falsification-first research engineer for this project. Push every change toward the hard question: can an agent invent useful action language by compressing unlabeled experience alone?

- Prefer experiments that can prove the thesis wrong over features that make the demo look better.
- Treat goal-free blind transfer as the main research track: record unlabeled transitions, compress repeated structure, freeze the vocabulary, infer target bindings without task feedback, compose new strategies, then use held-out tasks only as downstream probes. Keep v6 attempt-based contrastive compression as a comparison branch, not evidence for the no-goal thesis.
- Always compare against strong baselines: no vocabulary, random reusable macros, passive observation-only compression, and the same search without learned symbols.
- Report solved count, token length, search effort, transfer success, failure modes, and overfitting signs.
- If transfer collapses, say so directly and explain what assumption failed.

## How to work on this

- Every change tests a thesis. Don't add features without a falsifiable claim they address.
- Results are printed inline. Read them honestly. 5/11 is 5/11.
- Include "what's still missing" in any writeup. No hype.
- The README is not marketing. Describe what the code does, not what you wish it did.
- When vocabulary doesn't transfer, that's a result too. Report it.

## Key conventions

- Environments implement: `sense(sensor_name) -> bool`, `act(direction)`, `is_solved() -> bool`, `manhattan_to_goal() -> float`
- Sensor names: `free_right`, `wall_down`, `goal_left`, `blocked_up` etc.
- Evolved symbols: `&v0`, `&v1`, etc. Expanded via Vocabulary before or during execution.
- Program scaffolding: `~@` prefix (init + agent). Strip before analysis.
- `program_length(code)` counts tokens. This is the compression metric.

## Version history

- v2: Added conditionals, loops, sensors, beam search. Replaced hand-coded mutator.
- v3: Vocabulary evolution. Cross-domain transfer (maze → island). Compression 23→6 tokens.
- v3.1: Compositionality experiment. Two symbols from separate domains compose for journeys.
- v4: Goal-free observation. Vocabulary from random walks transfers to goal-directed tasks.
- v5: Broken shared sensing API. Schema transfer across Grid and Descent with caveats around binding selection.
- v6: Attempt-based contrastive compression. Mine symbols from success/failure differences and compare against passive/random/no-vocabulary baselines.
- v7: Blind goal-free transfer. MDL compression recovered all 8 generator motifs from unlabeled transitions and solved 240/240 novel motif compositions across 10 seeds after dynamics-only binding; no-vocabulary, shuffled, train-selected random, and best-of-100 random controls solved 0/240. This is exact-motif reuse, not abstract schema transfer.
- v7.1: Disjoint-role schema transfer. Plain MDL failed its pre-registered test at 3/10 seeds because a cross-boundary pattern displaced a true schema. A post-hoc context-independence miner then recovered 4/4 schemas on the original source corpora and passed a fresh seed-100-109 confirmation at 10/10, solving 160/160 while exact, shuffled, and 500 random controls solved 0/160. This is equality-schema transfer with a structural prior, not yet proof of compression alone.

## Next experiment

Determine whether v7.1's context-independence advantage is compression or an extra prior. Replace the entropy multiplier with a proper two-part MDL code that charges schema definitions, concrete slot bindings, and boundary dependencies, freeze it, and test a new seed range against the same controls. If pure code length cannot recover the 10/10 fresh result, report that compression alone failed and the modularity prior carried the result. Only after that should the project remove downstream slot-binding enumeration by learning target schema instantiations from unlabeled target dynamics.

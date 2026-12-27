# GlyphCode (`glyph-agi`)

Symbolic program synthesis under compression pressure. Falsification-first AGI research, not a product.

## Core Thesis & Goal

**Thesis:** Intelligence = compression. Rather than searching for one-off programs inside a fixed vocabulary, an agent should compress unlabeled cause-and-effect transitions (`(before, action, after)`) into reusable symbolic abstractions (`&vN`), freeze that vocabulary, and transfer it to unseen, renamed domains without goals, rewards, or task labels.

**Goal:** Prove or falsify whether symbols induced from unlabeled experience alone beat strong controls (no vocabulary, exact n-grams, standard flat MDL, shuffled macros/schemas, and matched random baselines) on held-out compositional tasks under a tight search budget.

## How to Measure (Compiler-Style Verifier)

Run the deterministic verifier (Python 3 stdlib only, zero external dependencies):

```bash
python3 bench.py          # Fast gate (~10-20s): 16 unit tests + 3-seed v7, v7.1, and v8 transfer
python3 bench.py --full   # Full pre-registered suite (10 seeds, 100 random controls)
```

`bench.py` exits `0` only if all unit tests, blind-transfer gates, relational-schema transfer gates, and blind continuous-physics gates pass, and writes a JSON receipt to `results/latest.json`.

## Lineage (`v4` → `v8`)

- `glyph-agi-v4/`: Goal-free trajectory compression from random walks transferred to downstream tasks.
- `glyph-agi-v5/`: Cross-domain schema transfer across Grid and Descent worlds.
- `glyph-agi-v6/`: Attempt-based contrastive compression (`CONTRASTIVE_EXPERIMENT.md`).
- `glyph-agi-v7/`:
  - `main.py` & `BLIND_TRANSFER_EXPERIMENT.md`: Goal-free MDL vocabulary induction + dynamics-only cross-domain binding firewall (`10/10` seeds, `240/240` held-out vs `0/240` controls). *(Note: `v7/main.py` was reconstructed from `test_main.py`, `BLIND_TRANSFER_EXPERIMENT.md`, and `schema_transfer.py` after the original copy became iCloud-evicted; all other versions and `v7.1` are original.)*
  - `schema_transfer.py` & `SCHEMA_TRANSFER_EXPERIMENT.md` (`v7.1`): Disjoint-role relational schema transfer (`10/10` fresh-seed confirmation, `160/160` solved vs `0/160` across exact, shuffled, and random controls).
- `glyph-agi-v8/`:
  - `physics_env.py` & `blind_physics.py`: Blind continuous-physics transfer on a 2D Newtonian orbital verifier. Discovers maneuvers on Source World A (`mu=1, r_start=1`), compresses them under two-part MDL, infers anonymous channel roles/signs/scale on unseen World B from 5 unlabeled `probe_dynamics` calls, and evaluates under a strict 25-try budget (`39/40` solved across 10 seeds at `1.51` mean tries vs `0/40` No-Vocabulary, `3/40` Shuffled, `11/40` Best-random).
  - `llm_fork_runner.py`: Logprob uncertainty-forking LLM runner with stopword/decision-token filtering (`--mode blind` or `--mode textbook`). Defaults to Vertex AI (`gemini-2.5-flash` with `responseLogprobs=True`), with `--provider openai` also supported.
  - *What's still missing in `v8`:* World B shares the same underlying inverse-square gravity law as World A (testing scale/channel-blind transfer, not cross-law transfer like drag or 3-body yet).

## Next Experiment (`v7.2` — Open Falsification Target)

Determine whether `v7.1`'s context-independence advantage is pure compression or an extra modularity prior:
1. Replace the entropy multiplier in `schema_transfer.py` with a proper two-part MDL code charging schema definitions, concrete slot bindings, and boundary dependencies.
2. Freeze it and run against the same fresh-seed range and controls.
3. If pure code length cannot recover `10/10`, report honestly that compression alone failed and the modularity prior carried the result.

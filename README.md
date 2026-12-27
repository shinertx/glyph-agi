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
  - `TWO_PART_MDL_EXPERIMENT.md` (`v7.2`): Strict two-part bit-length MDL (`--miner twopart-mdl`, zero entropy multiplier) recovered `4/4` oracle schemas on all `10/10` fresh seeds `200..209` (`160/160` vs `0/160` across all controls), confirming pure compression recovers the schemas without an extra modularity prior.
- `glyph-agi-v8/`:
  - `physics_env.py` & `blind_physics.py`: Blind continuous-physics transfer on a 2D Newtonian orbital verifier. Discovers maneuvers on Source World A (`mu=1, r_start=1`), compresses them under two-part MDL, infers anonymous channel roles/signs/`mu`/`r_start` on unseen World B from 5 unlabeled `probe_dynamics` calls, and evaluates under a strict 25-try budget (`39/40` solved across 10 seeds at `1.51` mean tries vs `0/40` No-Vocabulary, `3/40` Shuffled, `11/40` Best-random).
  - `cross_law_physics.py` (`v8.1`): Cross-law transfer from pure 2-body World A to World B with quadratic drag + 3-body gravitational perturbation (`40`-try budget, `10` seeds). Zero-shot rescaling collapsed to `0/40`, 4D adapted `GlyphCode` solved `28/40` (`70%`, `mean_tries=15.00`) vs `0/40` No-Vocabulary, `3/40` Shuffled, and `13/40` Best-random (`VERDICT: FAIL` against the `80%` gate, showing frozen 2-body schemas need a residual dynamics/correction term to clear `80%+` under new force laws).
  - `llm_fork_runner.py`: Logprob uncertainty-forking LLM runner with stopword/decision-token filtering (`--mode blind` or `--mode textbook`). Defaults to Vertex AI (`gemini-2.5-flash` with `responseLogprobs=True`), with `--provider openai` also supported.
- `glyph-agi-arc/`:
  - Uncherry-picked head-to-head on the first 20 official `fchollet/ARC-AGI` evaluation tasks (`00576224` through `0e671a1a`):
    - **Pure Zero-Data `GlyphCode` MDL** (`arc_mdl_solver.py`, 16 generic grid primitives, zero LLM, zero training data): **`1/20`** (`0c786b71` via `rot180 -> mirror_h_concat -> mirror_v_concat` in `10.69s` — a task `gemini-2.5-flash` failed).
    - **Raw `gemini-2.5-flash` Direct** (`arc_llm_bench.py`, `thinkingBudget=0`): **`2/20`** (`00576224`, `0607ce86`).
    - **`GlyphCode` MDL + Verifier + `gemini-2.5-flash`** (`thinkingBudget=0`, 1 refinement round): **`1/20`** (`00576224`, `train_verified=1/20`).
    - **With thinking enabled (`thinkingBudget=2048`, `max_tokens=4096`, `results_eval20_thinking.json`):**
      - **Raw `gemini-2.5-flash` Direct:** **`5/20`** (`25%`: `00576224`, `009d5c81`, `0607ce86`, `0b17323b`, `0c786b71`).
      - **`GlyphCode` MDL + Verifier + `gemini-2.5-flash`:** **`6/20`** (`30%`: `00576224`, `009d5c81`, `00dbd492`, `070dd51e`, `0b17323b`, `0bb8deee`; `train_verified=6/20`, 100% test precision on verified programs, solving 3 tasks Direct missed; `8/20` combined).
    - **On `gemini-helium` (`location=global`, native default thinking, `results_eval20_helium.json`):**
      - **Raw `gemini-helium` Direct:** **`13/20`** (`65%`).
      - **`GlyphCode` MDL + Verifier + `gemini-helium`:** **`13/20`** (`65%`, `train_verified=13/20`, 100% test precision on verified programs).
      - **Combined Union (`Direct` ∪ `GlyphCode MDL + Verifier`):** **`16/20`** (`80%`), with `GlyphCode` solving 3 tasks Direct missed (`070dd51e`, `08573cc6`, `0d87d2a6`) and Direct solving 3 tasks `GlyphCode` missed (`009d5c81`, `0607ce86`, `0a1d4ef5`).
    - *Honest takeaway:* Turning thinking on lifted `GlyphCode MDL + Verifier` from `1/20` to `6/20` (`30%`), beating raw `gemini-2.5-flash` (`5/20`) on the exact same 20 tasks with zero overfitting on train-verified programs.

## Next Open Targets

1. **`v7.3` (Autonomous Slot Binding):** Remove downstream permutation enumeration in `schema_transfer.py` by learning target schema instantiations from unlabeled target dynamics.
2. **`v8.2` (Residual Law Compression):** Learn a compact 1-step/short-horizon correction term for drag and 3-body perturbations so `v8.1` clears the `80%+` gate within a tight try budget.

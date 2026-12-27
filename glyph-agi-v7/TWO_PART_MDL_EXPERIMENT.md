# GlyphCode v7.2: Two-Part MDL vs Modularity Prior

## Question
Did `v7.1`'s jump from `3/10` (`plain`) to `10/10` (`context`) require an extra context-independence / modularity prior, or does strict two-part bit-length MDL (`L(H) + L(D | H)`) recover the true relational schemas on its own?

## Change Tested
Added `learn_two_part_mdl_schemas` (`--miner twopart-mdl`) to `schema_transfer.py`:
- **No entropy multiplier.**
- Model code length `L(H)` charges `log2(max_schemas + 1)` plus `log2(max_len) + len(P) * log2(arity(P))` bits per schema.
- Data code length `L(D | H)` uses exact DP segmentation charging `log2(|SOURCE_ROLES| + |H|)` per segment plus `log2(P(|SOURCE_ROLES|, arity(P)))` binding bits whenever a schema is instantiated.
- Greedy forward selection over the top 40 candidate patterns by raw gain.

## Pre-Registered Fresh-Seed Run (`seeds 200..209`, `50` random schemas/seed)
Command:
```bash
python3 schema_transfer.py --miner twopart-mdl --seeds 10 --seed-offset 200 --random-schemas 50
```

Observed results:
- **Seeds passing:** `10/10` (required `8/10`)
- **Oracle schemas recovered:** `4/4` on all `10/10` seeds
- **Goal-free two-part MDL:** `160/160` (`16/16` per seed)
- **No vocabulary / exact n-gram / standard exact MDL / shuffled:** `0/160`
- **50 matched random schemas/seed:** `avg 0.00/16`, `max 0.00/16`
- **Verdict:** `NARROW RELATIONAL-SCHEMA CLAIM SUPPORTED`

## Conclusion
Strict two-part bit-length MDL with DP segmentation recovers `4/4` relational schemas without any entropy multiplier, answering the `v7.2` open question in `AGENTS.md` in favor of pure compression.

## What Is Still Missing
- Schemas richer than equality patterns.
- Autonomous slot binding rather than downstream enumeration.
- Non-identical and noisy cross-domain dynamics.

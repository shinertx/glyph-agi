# Relational Schema Transfer Experiment

## Claim

Test whether compression of unlabeled transitions can discover reusable
relational action schemas when no exact source action fragment can transfer.

## Protocol Fixed Before The First Full Run

- The source behavior stream uses latent roles `0-5`.
- The target downstream tasks use disjoint latent roles `6-11`.
- Source and target action names are disjoint and randomly permuted.
- Global source-to-target role identity is inferred only from unlabeled action
  effects.
- The learner receives transition traces only. It receives no goal, reward,
  distance, success, failure, or downstream task.
- Learned schemas are equality patterns such as `A B C D C B A`; concrete
  source action names are not retained in the schema.
- Schema dictionary cost includes the pattern definition. Every use also pays
  for its concrete slot bindings.
- The schema vocabulary is frozen before calibration and holdout tasks exist.
- Concrete schema bindings are enumerated during the downstream search and
  charged through candidate count. They are not selected while learning.
- Holdout compositions are unique and share no exact source fragment of length
  three or greater.

## Controls

- No vocabulary.
- Exact n-gram frequency macros.
- Standard exact MDL dictionary compression from v7.
- Shuffled learned schema patterns.
- Calibration-selected matched random schemas.
- Best-of-random holdout diagnostic.
- Oracle relational schemas for search headroom.

Every method gets the same downstream prefix-feedback search, six-symbol
budget, primitive actions, and dynamics-derived target role map.

## Pass Rule

A seed passes only when:

- All integrity checks pass and maximum exact source-target overlap is below
  three actions.
- Dynamics-only role binding is `100%` accurate.
- The learned schema dictionary lowers source description length after paying
  dictionary and per-use binding costs.
- Oracle schemas solve all holdout tasks.
- Learned schemas solve at least `80%` of holdout tasks.
- Learned schemas beat no vocabulary, exact n-grams, exact MDL, shuffled
  schemas, calibration-selected random schemas, and best-of-random on held-out
  solved count.

The narrow relational-schema claim requires at least `8/10` seeds to pass.
The first full holdout run will be retained without tuning constants from its
result.

## Known Limits Before Running

- Equality patterns are a deliberately small form of abstraction.
- Source and target roles are separated by construction.
- Observable action effects are exactly matchable across domains.
- Schema slot assignments are enumerated during downstream search rather than
  inferred autonomously.
- The downstream probe exposes prefix progress.

## First Run

Command:

```bash
python3 -u schema_transfer.py --seeds 10 --random-schemas 50
```

Result:

- Full pre-registered seed passes: `3/10` (required `8/10`).
- Mean learned-schema holdout: `8.3/16` solved.
- Seeds recovering all four generator schemas: `3/10`; those seeds solved
  `16/16`.
- Seeds recovering only three generator schemas: `7/10`; those seeds solved
  between `2/16` and `8/16`.
- No vocabulary, exact n-grams, standard exact MDL, shuffled schemas,
  calibration-selected random schemas, and best-of-50 random schemas all
  solved `0/160` across the ten holdouts.
- Oracle schemas solved `160/160`.
- Dynamics-only role binding was `100%` on every seed.
- Maximum exact source-target overlap was `0` actions on every seed.
- Mean source description length, including schema dictionary and per-use
  bindings: `10480.8 -> 7715.8` tokens.

The pre-registered relational-schema claim **failed**. Goal-free schema mining
substantially compressed every source corpus and sometimes transferred
perfectly, but it did not reliably select the complete reusable schema set.

## Failure Diagnosis

In all seven failed seeds, one true schema was displaced by the same
cross-boundary pattern, `A B C D B A C`. On seed 0 that accidental pattern
appeared `438` times and had a plain MDL gain of `868`, while the displaced true
schema appeared `402` times with gain `796`.

The false pattern is not context-independent. Its adjacent action relations
have only `2.60` bits of entropy, while the four true schemas range from `4.19`
to `4.30` bits. This suggests a source-only, goal-free correction: prefer
patterns that both compress and remain independent of their external context.

Any context-independence miner tested on seeds `0-9` is post-hoc diagnostic
evidence only. A positive claim requires a new fixed holdout seed range after
the miner is frozen.

## Fresh Confirmation Protocol

The post-hoc source-only diagnostic multiplies each schema's net MDL gain by
the entropy of its left/right boundary relations. This favors patterns that
compress while appearing independently of neighboring action roles. It uses no
goal, task, reward, or target trace.

On the original source corpora, this frozen score recovered all `4/4` true
schemas on `10/10` seeds. That is diagnostic evidence only.

Fresh confirmation is fixed before execution:

```bash
python3 -u schema_transfer.py --miner context --seed-offset 100 \
  --seeds 10 --random-schemas 50
```

The world, task, search, baseline, random-control, integrity, and `8/10` pass
rules remain unchanged. Seeds `100-109` have not been used to design or inspect
the miner. Their result will be retained without tuning.

Fresh confirmation result:

- Full seed passes: `10/10` (required `8/10`).
- Context-independent learned schemas: `160/160` held-out tasks solved.
- No vocabulary, exact n-grams, standard exact MDL, shuffled schemas,
  calibration-selected random schemas, and best-of-50 random schemas:
  `0/160` solved.
- Random controls evaluated: `500`; full-transfer random controls: `0`.
- Oracle schemas: `160/160` solved.
- True schemas recovered: `4/4` on every fresh seed.
- Dynamics-only binding: `100%` on every seed.
- Maximum exact source-target action overlap: `0` on every seed.
- Mean source description length: `10381.9 -> 7195.5` tokens, including
  schema definitions and per-use slot bindings.

The fresh confirmation supports a narrow result: source-only relational
schemas can transfer across completely disjoint primitive role sets and beat
exact compression and strong random controls.

## Honest Interpretation

This is proof rung 2: **goal-free equality-schema recovery and transfer with a
context-independence structural prior**.

The original plain-MDL run failed `3/10`. Multiplying MDL gain by boundary
entropy fixed schema selection and then passed `10/10` fresh seeds. Boundary
entropy uses only unlabeled source traces, but it is currently a heuristic
selection objective, not a derived code length. Therefore this result does not
yet prove the strongest claim that compression pressure alone is sufficient.

Schema slot assignments are also still enumerated during goal-directed search.
The result proves that the frozen abstract patterns are useful; it does not
prove autonomous target-side schema binding.

## Next Falsification Target

Replace the context-independence multiplier with a proper two-part MDL code
that charges for schema definitions, concrete slot bindings, and predictable
boundary dependencies. Freeze that pure description-length objective before a
new seed range. If it cannot reproduce the context-aware result, the project
must report that an extra modularity prior, not compression alone, produced
proof rung 2.

After that test, remove downstream slot-binding enumeration by learning and
freezing target schema instantiations from unlabeled target dynamics before any
task is evaluated.

# Attempt-Based Contrastive Compression Experiment

## Question

Can an agent invent reusable action language by compressing the difference between failed and successful experience, then use that language to improve search and transfer in a different environment?

## Current Semantic Decision

The primary GlyphCode thesis is flat-preserving program compression: a learned symbol may shorten the search/program description, but executing the symbol must be behaviorally equivalent to expanding its rules in place.

The gated/always-on subpolicy executor is now treated as an ablation and possible separate thesis. It can improve solved count, but that improvement is not evidence for flat vocabulary compression.

The sequence-language diagnostic is a second flat-preserving ablation: symbols still expand to ordinary rules, but the executor treats the flat program as an ordered action sequence instead of a priority list. This gives repeated rules behavioral meaning and tests whether compressed flat symbols can help search longer programs.

## Current Setup

- Source domain: Grid worlds.
- Target domain: Descent worlds.
- Shared sensor/action names: none.
- Attempt source: 900 random source-domain policies.
- Symbol types:
  - Contrastive symbols: world-state causal transition fragments containing before-state features, fired rule, after-state features, movement, and outcome, overrepresented in improvement/solution steps versus crash/no-improvement steps.
  - Passive symbols: frequent world-state causal transition fragments across all attempts, ignoring outcome.
  - Random symbols: random reusable fragments.
  - Context-gated symbols: learned symbols that can execute only when the current target state exactly matches their learned causal trigger.
  - Abstract-trigger symbols: context-gated symbols whose triggers wildcard state features that vary across source examples.
  - Flat-preserving executor controls: symbol search with compressed syntax, but execution is exactly equivalent to expanding the symbol's rules in place.
  - Matched always-on subpolicy controls: the same learned or random abstract fragments with all trigger predicates disabled.
- Transfer test: target-domain beam search with each symbol set.
- Primitive upper-bound diagnostic: enumerate all distinct primitive priority policies after duplicate-rule canonicalization.
- Sequence-language diagnostic: source and target paths share reusable three-step motifs; no-vocabulary sequence search is limited to five symbol steps, while compressed symbols may expand to longer flat sequences.
- Role-binding sensitivity diagnostic: enumerate all 24 target direction-pair bindings for the sequence stress suite and compare the hand-defined mapping against the best mapping.

Important caveat: this first v6 track still uses hand-defined role slots (`s0/a0`, `s1/a1`, etc.) to map Grid to Descent. It tests contrastive compression, not autonomous binding discovery.

Second caveat: abstract-trigger symbols use a simple invariant-feature rule. They do not yet learn a validated causal predicate.

## Latest Run

Command:

```bash
python3 -u main.py
```

The latest run was repeated after a primitive priority-language upper-bound diagnostic was added. Random abstract-trigger macros still beat contrastive abstract-trigger symbols. Removing the compression bonus did not change the random advantage, flat-equivalent evaluation showed that context-symbol programs are not behaviorally equivalent to flat macro expansion, same-fragment always-on controls showed that contrastive trigger predicates add no solved-count advantage, flat-preserving execution removed the random abstract advantage, and the full primitive priority-language search found no policy above the 5/8 baseline.

The strongest new diagnostic is:

> Contrastive abstract triggers averaged 5.00/8, the same contrastive fragments as always-on subpolicies averaged 5.00/8, and contrastive flat-preserving execution averaged 5.00/8. Random abstract triggers averaged 6.00/8, the same random fragments as always-on subpolicies averaged 6.60/8, but random flat-preserving execution averaged 5.00/8. All 65 distinct primitive priority policies also top out at 5/8.

This is evidence that the current solved-count improvement is driven by subpolicy executor/search semantics, not learned causal trigger abstraction or priority-list flat program compression. The primary priority-list flat thesis remains unsupported, and the current flat primitive priority language has almost no behavioral headroom: repeated rules collapse to the first occurrence, leaving only 65 distinct priority policies.

The sequence-language ablation does create flat-preserving headroom:

> No-vocabulary sequence search solved 0/5, passive sequence symbols solved 0/5, and contrastive compressed sequence symbols solved 5/5. A 40-seed random-symbol sweep averaged 2.50/5 with a 0-5 range, so contrastive beats passive and average random, but not the best random seed. This proves that a flat-preserving sequential executor can make compression useful for search, but it does not yet prove contrastive learning.

The sequence stress suite makes that boundary sharper:

> Across five longer sequence motifs, contrastive symbols solved 5/5 motifs and passive symbols solved 0/5. Random-symbol sweeps averaged 1.27/5 across motifs, but best-of-random still solved every motif. Contrastive tied best-random solved count while using fewer searched candidates on 5/5 motifs and no more symbol tokens on 4/5. The setup now shows strong average-random separation and a search-effort edge over best-random, but still fails the best-of-random solved-count control.

The same-vocabulary stress-suite control is stricter:

> One contrastive vocabulary solved 25/25 stress worlds with 4,229 searched candidates and 19 total symbol tokens. Passive solved 0/25. Across 200 random vocabularies reused across the whole stress suite, random averaged 7.00/25 and ranged from 0/25 to 25/25. The best random vocabulary still solved 25/25, using 4,447 candidates and 17 symbol tokens. Contrastive has a search-effort edge, but still no solved-count win over best-of-random.

The train-selected random transfer control removes the full-suite selection objection:

> Selecting random vocabularies only on train motifs (`current7`, `repeat9`, `repeat10`) still picked seed `22110`, which solved 15/15 train and 10/10 held-out motif worlds (`pairchain8`, `pairchain9`) with 10+7 split-suite symbol tokens. Contrastive solved the same 15/15 train and 10/10 held-out motif worlds with 11+8 split-suite symbol tokens. Of 200 random vocabularies, 36 tied the best train solved count and 29 solved both train and held-out motifs. This means the current sequence target suite is too easy for random reusable symbols even under train-selected transfer.

The matched long-random control makes the token gap harder to dismiss:

> Allowing random vocabularies to use fragments up to six rules lowered the random average to 3.81/25 across 80 vocabularies, but the best long-random vocabulary still solved 25/25 with 3,908 searched candidates and 16 symbol tokens. The current contrastive vocabulary still does not beat best-of-random on token count.

The role-binding sensitivity diagnostic makes the hand-defined binding caveat more concrete:

> Across all 24 target direction-pair role mappings, the hand-defined mapping `0123` solved 25/25 with 4,229 candidates and 19 symbol tokens. The best mapping `0321` also solved 25/25 but used 4,214 candidates and 19 symbol tokens. Four mappings tied the best solved count: `0321`, `0231`, `0123`, and `0132`. Two mappings ranked better than the hand-defined mapping by solved count, token count, then candidate count: `0321` and `0231`. Selecting a binding from target train worlds only chose mapping `0321`, which solved 15/15 train and 10/10 holdout, but the same four mappings tied on train solved count. A cross-motif split that selected on `current7`, `repeat9`, and `repeat10` also chose `0321` and solved held-out `pairchain8`/`pairchain9` motifs 10/10, with the same 4/24 train tie. The current result can enumerate a useful role binding from target feedback, but it does not learn binding autonomously and the train signal is underdetermined.

The contrastive symbol-budget check rules out the simplest fix:

> Raising the contrastive symbol cap from 6 to 10 did not change solved count or total symbol tokens on the stress suite: both solved 25/25 with 19 symbol tokens. It only increased searched candidates from 4,229 to 5,912. The current gap is not just that too few contrastive symbols are kept.

The miner ablations rule out three easy alternatives:

> Trace-only contrastive mining still solved 25/25 but worsened search and compression, 4,404 candidates and 20 symbol tokens. Direct trace-compression frequency collapsed to 10/25 with 25 symbol tokens. Long trace contrastive mining up to six-rule fragments also solved 25/25 but worsened to 4,356 candidates and 20 symbol tokens. The current transition-signature contrastive miner is still the best of these simple miners.

## Results

| Case | Solved | Expanded tokens | Symbol tokens | Candidates scored |
| --- | ---: | ---: | ---: | ---: |
| No vocabulary | 5/8 | 3 | 3 | 277 |
| Same search without learned symbols | 5/8 | 3 | 3 | 277 |
| Passive observation-only symbols | 5/8 | 3 | 2 | 741 |
| Random reusable macros | 5/8 | 3 | 2 | 774 |
| Contrastive success-vs-failure symbols | 5/8 | 4 | 2 | 656 |
| Passive context-gated symbols | 5/8 | 4 | 3 | 827 |
| Random context-gated macros | 5/8 | 3 | 3 | 813 |
| Contrastive context-gated symbols | 5/8 | 3 | 3 | 813 |
| Passive abstract-trigger symbols | 5/8 | 3 | 3 | 825 |
| Random abstract-trigger macros | 6/8 | 7 | 4 | 807 |
| Random abstract symbols flat-preserving executor | 5/8 | 4 | 3 | 809 |
| Random abstract fragments always-on | 5/8 | 5 | 3 | 815 |
| Contrastive abstract-trigger symbols | 5/8 | 3 | 3 | 831 |
| Contrastive abstract symbols flat-preserving executor | 5/8 | 6 | 3 | 795 |
| Contrastive abstract fragments always-on | 5/8 | 3 | 3 | 822 |
| Source-free random-trigger macros | 5/8 | 5 | 2 | 713 |
| Always-on random macros | 5/8 | 4 | 2 | 695 |
| Random abstract-trigger macros no bonus | 6/8 | 7 | 4 | 807 |
| Always-on random macros no bonus | 5/8 | 3 | 3 | 695 |
| Always-on random flat macros | 5/8 | 4 | 2 | 650 |
| Always-on random flat macros no bonus | 5/8 | 4 | 2 | 650 |

Five-seed aggregate:

| Case | Avg solved | Best solved | Flat-equivalent avg | Avg symbol tokens | Avg candidates scored |
| --- | ---: | ---: | ---: | ---: | ---: |
| No vocabulary | 5.00/8 | 5/8 | n/a | 3.00 | 277.0 |
| Same search without learned symbols | 5.00/8 | 5/8 | n/a | 3.00 | 277.0 |
| Passive observation-only symbols | 5.00/8 | 5/8 | n/a | 2.00 | 741.0 |
| Random reusable macros | 4.60/8 | 5/8 | n/a | 2.00 | 766.8 |
| Contrastive success-vs-failure symbols | 5.00/8 | 5/8 | n/a | 2.00 | 641.0 |
| Passive context-gated symbols | 5.00/8 | 5/8 | 0.00/8 | 3.00 | 827.8 |
| Random context-gated macros | 5.00/8 | 5/8 | 2.20/8 | 3.00 | 821.0 |
| Contrastive context-gated symbols | 5.00/8 | 5/8 | 5.00/8 | 3.00 | 813.0 |
| Passive abstract-trigger symbols | 5.00/8 | 5/8 | 5.00/8 | 3.00 | 825.0 |
| Random abstract-trigger macros | 6.00/8 | 7/8 | 4.00/8 | 3.40 | 789.0 |
| Random abstract symbols flat-preserving executor | 5.00/8 | 5/8 | 5.00/8 | 2.20 | 732.6 |
| Random abstract fragments always-on | 6.60/8 | 7/8 | 4.00/8 | 2.60 | 759.4 |
| Contrastive abstract-trigger symbols | 5.00/8 | 5/8 | 5.00/8 | 3.00 | 831.0 |
| Contrastive abstract symbols flat-preserving executor | 5.00/8 | 5/8 | 5.00/8 | 3.00 | 795.0 |
| Contrastive abstract fragments always-on | 5.00/8 | 5/8 | 5.00/8 | 3.00 | 822.0 |
| Source-free random-trigger macros | 5.00/8 | 6/8 | 0.00/8 | 3.00 | 797.2 |
| Always-on random macros | 5.80/8 | 7/8 | 5.00/8 | 2.40 | 667.6 |
| Random abstract-trigger macros no bonus | 6.00/8 | 7/8 | 4.00/8 | 3.40 | 789.0 |
| Always-on random macros no bonus | 5.80/8 | 7/8 | 5.00/8 | 2.80 | 667.6 |
| Always-on random flat macros | 5.00/8 | 5/8 | n/a | 2.40 | 671.4 |
| Always-on random flat macros no bonus | 5.00/8 | 5/8 | n/a | 2.40 | 671.4 |

Random abstract-control sweep:

| Sweep | Random seeds | Avg solved | Range | Avg symbol tokens | Avg candidates scored | Best seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random abstract-trigger macros | 40 | 5.62/8 | 4-7/8 | 2.90 | 783.2 | 4044 |

Primitive priority-language upper bound:

| Search | Distinct policies | Canonicalization check | Best solved | Best policy |
| --- | ---: | --- | ---: | --- |
| All primitive priority policies | 65 | pass | 5/8 | `?s0->$a0 ?s1->$a1 ?s2->$a2` |

Sequence-language headroom:

| Case | Solved | Expanded tokens | Symbol tokens | Candidates scored |
| --- | ---: | ---: | ---: | ---: |
| Sequence no vocabulary | 0/5 | 5 | 5 | 341 |
| Sequence passive symbols | 0/5 | 6 | 5 | 960 |
| Sequence random symbols | 5/5 | 7 | 3 | 910 |
| Sequence contrastive symbols | 5/5 | 7 | 3 | 833 |
| Sequence contrastive symbols no bonus | 5/5 | 7 | 3 | 833 |

Sequence random-symbol sweep:

| Sweep | Random seeds | Avg solved | Range | Avg symbol tokens | Best seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequence random symbols | 40 | 2.50/5 | 0-5/5 | 4.80 | 12033 |

Primitive sequence upper bound:

| Search | Max length | Candidates scored | Best solved | Best policy |
| --- | ---: | ---: | ---: | --- |
| Exhaustive primitive sequences | 6 | 5461 | 0/5 | `?s1->$a1 ?s0->$a0 ?s0->$a0 ?s1->$a1 ?s0->$a0 ?s0->$a0` |

Sequence stress suite:

| Motif | Length | No vocabulary | Passive | Contrastive | Contrastive search | Random avg | Best random | Best random search |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| current7 | 7 | 0/5 | 0/5 | 5/5 | 833 cand / 3 tok | 2.50/5 | 5/5 | 889 cand / 3 tok |
| repeat9 | 9 | 0/5 | 0/5 | 5/5 | 834 cand / 4 tok | 0.88/5 | 5/5 | 896 cand / 3 tok |
| repeat10 | 10 | 0/5 | 0/5 | 5/5 | 834 cand / 4 tok | 0.50/5 | 5/5 | 915 cand / 4 tok |
| pairchain8 | 8 | 0/5 | 0/5 | 5/5 | 864 cand / 4 tok | 1.62/5 | 5/5 | 946 cand / 5 tok |
| pairchain9 | 9 | 0/5 | 0/5 | 5/5 | 864 cand / 4 tok | 0.88/5 | 5/5 | 955 cand / 5 tok |

Same-vocabulary stress-suite control:

| Case | Solved | Candidates searched | Symbol tokens |
| --- | ---: | ---: | ---: |
| Contrastive vocabulary | 25/25 | 4229 | 19 |
| Passive vocabulary | 0/25 | 4800 | 25 |
| Random average across 200 vocabularies | 7.00/25 | n/a | n/a |
| Best same-vocabulary random | 25/25 | 4447 | 17 |
| Train-selected random transfer seed `22110` | 25/25 | 4447 | 17 |
| Long-random average across 80 vocabularies | 3.81/25 | n/a | n/a |
| Best matched long-random | 25/25 | 3908 | 16 |

Train-selected random transfer split:

| Case | Train motifs | Held-out motifs | Split tokens |
| --- | ---: | ---: | ---: |
| Contrastive vocabulary | 15/15 | 10/10 | 11 + 8 |
| Selected random vocabulary `22110` | 15/15 | 10/10 | 10 + 7 |
| Random vocabularies tied on train solved count | 36/200 | n/a | n/a |
| Random vocabularies with full train+held-out transfer | 29/200 | n/a | n/a |
| Random average held-out solved count | n/a | 2.73/10 | n/a |

Role-binding sensitivity:

| Case | Solved | Candidates searched | Symbol tokens |
| --- | ---: | ---: | ---: |
| Hand-defined mapping `0123` | 25/25 | 4229 | 19 |
| Best mapping `0321` | 25/25 | 4214 | 19 |
| Train-selected mapping `0321` | 25/25 | 4214 | 19 |
| Cross-motif train-selected mapping `0321` | 25/25 | n/a | n/a |
| Mappings tied for best solved count | 4/24 | n/a | n/a |
| Mappings tied on train solved count | 4/24 | n/a | n/a |
| Mappings better than hand-defined | 2/24 | n/a | n/a |

Best-solved tied mappings: `0321` (25/25, 4,214 candidates, 19 tokens), `0231` (25/25, 4,224 candidates, 19 tokens), `0123` (25/25, 4,229 candidates, 19 tokens), and `0132` (25/25, 4,251 candidates, 19 tokens).

Cross-motif train-tied mappings all solved 15/15 train and 10/10 held-out motif worlds: `0321`, `0231`, `0123`, and `0132`.

Contrastive symbol-budget sensitivity:

| Max contrastive symbols | Solved | Candidates searched | Symbol tokens |
| ---: | ---: | ---: | ---: |
| 6 | 25/25 | 4229 | 19 |
| 10 | 25/25 | 5912 | 19 |

Sequence miner ablations:

| Miner | Solved | Candidates searched | Symbol tokens |
| --- | ---: | ---: | ---: |
| Transition-signature contrastive | 25/25 | 4229 | 19 |
| Trace-only contrastive | 25/25 | 4404 | 20 |
| Trace-compression frequency | 10/25 | 4461 | 25 |
| Long trace contrastive <=6 | 25/25 | 4356 | 20 |

Best source attempt:

```text
?s1->$a1 ?s0->$a0 ?s0->$a0 ?s1->$a1 ?s2->$a2
```

Contrastive target policy:

```text
?s0->$a0 ?s1->$a1 ?s1->$a1 ?s2->$a2
```

Contrastive context-gated target program:

```text
?s0->$a0 ?s1->$a1 ?s2->$a2
```

Random abstract-trigger target program:

```text
&ra5[?s3->$a3 ?s1->$a1 ?s1->$a1] ?s0->$a0 ?s2->$a2 &ra1[?s2->$a2 ?s1->$a1]
```

Random abstract flat-preserving target program:

```text
?s0->$a0 ?s1->$a1 &ra1[?s2->$a2 ?s1->$a1]
```

Random abstract fragments always-on target program:

```text
?s0->$a0 ?s2->$a2 &rao5[?s3->$a3 ?s1->$a1 ?s1->$a1]
```

Best random abstract sweep program:

```text
?s0->$a0 ?s2->$a2 &ra5[?s1->$a1 ?s1->$a1 ?s1->$a1]
```

Contrastive abstract-trigger target program:

```text
?s0->$a0 ?s1->$a1 ?s2->$a2
```

Contrastive abstract flat-preserving target program:

```text
&ca0[?s0->$a0 ?s0->$a0] &ca3[?s1->$a1 ?s0->$a0 ?s0->$a0] ?s2->$a2
```

Contrastive abstract fragments always-on target program:

```text
?s0->$a0 ?s1->$a1 ?s2->$a2
```

Source-free random-trigger target program:

```text
&sf0[?s2->$a2 ?s3->$a3] &sf2[?s0->$a0 ?s1->$a1 ?s0->$a0]
```

Always-on random target program:

```text
&ao2[?s0->$a0 ?s1->$a1 ?s0->$a0] ?s2->$a2
```

Always-on random flat target policy:

```text
?s0->$a0 ?s1->$a1 ?s0->$a0 ?s2->$a2
```

## Primary Thesis Verdict

This run does not support the flat-preserving contrastive transfer claim:

- Primary case: contrastive abstract symbols under flat-preserving execution.
- Primary result: 5.00/8 average solved across five seeds.
- Best flat-semantics baseline: 5.00/8.
- All 65 distinct primitive priority policies also top out at 5/8.
- Random abstract symbols under flat-preserving execution also averaged 5.00/8.
- The result is a tie on solved count, not a transfer improvement.
- The current flat primitive language is behaviorally saturated: longer repeated-rule policies do not create new flat behavior.

## Subpolicy Artifact Check

The subpolicy executor results are still useful as controls, but they do not prove the flat-compression thesis:

- Contrastive symbols tied the best solved count at 5/8.
- Contrastive symbols did not beat no-vocabulary, same-search, passive, or random baselines on solved count.
- Contrastive symbols tied passive and random baselines on symbol-token compression.
- In the five-seed aggregate, contrastive symbols reduced search effort versus passive/random symbol searches, but not enough to improve solved count or compression.
- Richer before/after world-state causal signatures did not change the promoted executable fragments or the outcome metrics.
- Context-gated contrastive symbols did not improve target solved count, compression, or search effort.
- The contrastive context-gated search selected the same primitive target program as the no-vocabulary baseline.
- Abstract trigger generalization helped the random baseline, not contrastive mining.
- Random abstract-trigger macros averaged 6.00/8 across five seeds, while contrastive abstract-trigger symbols stayed at 5.00/8.
- The 40-run random abstract sweep averaged 5.62/8, still beating contrastive abstract-trigger symbols at 5.00/8.
- Random abstract performance ranged from 4/8 to 7/8, so random abstraction is noisy, but its mean still beats the current contrastive abstraction.
- Source-free random-trigger macros averaged 5.00/8, so arbitrary source-free predicates do not explain the random advantage.
- Always-on random macros averaged 5.80/8 and beat contrastive abstraction, so much of the random advantage likely comes from reusable macro search/compression effects rather than meaningful trigger abstraction.
- Removing the compression bonus did not change random abstract-trigger macro performance: 6.00/8 with or without the bonus.
- Removing the compression bonus did not change always-on random macro solved count: 5.80/8 with or without the bonus.
- Flattening the same always-on random macro fragments dropped to 5.00/8, so the advantage is tied to context-symbol execution semantics, not just the macro fragments being available.
- Random abstract context programs averaged 6.00/8, while their flat equivalents averaged only 4.00/8.
- Always-on context programs averaged 5.80/8, while their flat equivalents averaged 5.00/8.
- Contrastive abstract triggers averaged 5.00/8, and the same contrastive fragments as always-on subpolicies also averaged 5.00/8.
- Random abstract triggers averaged 6.00/8, while the same random fragments as always-on subpolicies averaged 6.60/8.
- Trigger predicates are not the source of the current advantage. In the random case, disabling triggers improved aggregate solved count.
- Random abstract symbols under flat-preserving execution averaged 5.00/8, matching the no-vocabulary baseline and losing the random subpolicy advantage.
- Contrastive abstract symbols under flat-preserving execution averaged 5.00/8, so flat program compression did not produce transfer improvement either.
- Full primitive priority-language search found the same `?s0->$a0 ?s1->$a1 ?s2->$a2` policy and no better solved count.
- Under sequence semantics, no-vocabulary search solved 0/5 because the target path requires seven expanded actions and search depth is five symbol steps.
- Under the same flat-preserving sequence semantics, contrastive and one random seed found expanded programs that solved 5/5, while passive symbols solved 0/5.
- A 40-seed random-symbol sweep averaged 2.50/5 with a 0-5 range.
- This means the sequence executor creates real compression-search headroom, and contrastive beats passive and average random, but the toy target is still too easy because the best random seed also solves 5/5.
- Across five longer sequence stress motifs, contrastive solved every motif, passive solved none, and random sweeps averaged 1.27/5.
- Best-of-random still solved every stress motif, so the current target family still does not prove contrastive learning on solved count.
- Contrastive did use fewer searched candidates than the best-random full-solve control on 5/5 stress motifs and no more symbol tokens on 4/5 motifs.
- With one random vocabulary reused across the whole stress suite, random averaged only 7.00/25, but the best of 200 random vocabularies still reached 25/25.
- Contrastive tied that best same-vocabulary random solved count and used fewer searched candidates, 4229 vs 4447, but the best random vocabulary used fewer symbol tokens, 17 vs 19.
- Selecting random vocabularies on train motifs only did not rescue the contrastive claim: the selected random vocabulary solved 15/15 train and 10/10 held-out motifs with 10+7 split tokens, while contrastive solved the same split with 11+8 split tokens.
- 29/200 random vocabularies fully transferred across the train/held-out motif split, so the current motif family is not a hard enough random-transfer control.
- Across 24 target direction-pair role mappings, the hand-defined mapping tied solved count at 25/25 but was not uniquely best; the best mapping used 4214 candidates vs 4229.
- Selecting the binding on target train worlds only chose the same `0321` mapping, solved 15/15 train and 10/10 holdout, but 4/24 mappings tied on train solved count.
- Selecting the binding on three motif families, `current7`, `repeat9`, and `repeat10`, again chose `0321` and solved held-out `pairchain8`/`pairchain9` motifs 10/10, but the train signal still had a 4/24 binding tie.
- This means the role-slot bridge is still a real unresolved binding problem, not just a harmless naming adapter.
- Increasing the contrastive symbol budget from 6 to 10 kept solved count and symbol tokens unchanged, 25/25 and 19 tokens, while increasing search cost from 4229 to 5912 candidates.
- Trace-only contrastive mining worsened the stress-suite result to 4404 candidates and 20 symbol tokens, while trace-compression frequency solved only 10/25 with 25 symbol tokens.

## What Failed To Prove

This does not prove that success/failure contrast invents action language that improves transfer. The strongest honest result is:

> Local transition-context contrastive mining produced reusable fragments, but in this small setup those fragments did not improve target solved count or compression over simpler baselines.

After the causal-signature upgrade, the stronger statement is:

> World-state causal transition mining still collapsed to the same plain executable fragments. The missing capability is not just better ranking evidence; it is making causal context affect how symbols bind or execute.

After the context-gated execution upgrade, the stronger statement is:

> Exact-match causal triggers did not transfer. Learned context must generalize across worlds, not memorize source-state signatures.

After the abstract-trigger upgrade, the strongest statement is:

> Naive trigger abstraction gave useful extra search power to random macros, while contrastive abstract symbols still collapsed to the primitive baseline. The current contrastive scoring does not identify the abstractions that transfer.

After the random-control sweep, the stronger statement is:

> The random abstract win is not only a single lucky seed. Random abstraction is noisy, but across 40 random-control runs it still beats the current contrastive abstract miner on average.

After the source-free and always-on ablations, the stronger statement is:

> Source-free random triggers do not help, but always-on random macros do. The current result is more likely a macro/search/compression artifact than evidence for learned causal trigger abstraction.

After the compression-bonus and flat-macro ablations, the stronger statement is:

> The random advantage survives without compression bonus but disappears when the same always-on fragments are flattened. The artifact is in the context-symbol executor/search semantics, not in compression scoring.

After the flat-equivalent diagnostic, the strongest statement is:

> The context-symbol executor is not equivalent to flat macro expansion. It behaves like a gated subpolicy selector, and that executor can make random symbols useful even when the same flattened rules fail.

After the matched always-on subpolicy diagnostic, the stronger statement is:

> The current trigger predicates do not explain the advantage. Contrastive triggers tie their own always-on controls, and random always-on subpolicies outperform random triggered subpolicies in aggregate. The remaining artifact is the subpolicy executor/search space itself.

After the flat-preserving executor diagnostic, the strongest statement is:

> When symbols are forced to behave exactly like their expanded flat rules, both random and contrastive abstract symbols fall back to 5.00/8. The extra solved count lives in the gated/always-on subpolicy executor, not in flat compression.

After the primitive priority-language upper-bound diagnostic, the stronger statement is:

> This setup is not currently a good proof arena for flat-preserving vocabulary transfer. Because flat policies are just primitive priority lists, repeated rules collapse away. There are only 65 distinct primitive priority policies, and the best solves 5/8. Learned flat symbols have no solved-count headroom unless the flat language gains richer conditions, memory, sequencing, or a target suite that rewards behavior outside this priority-list ceiling.

After the sequence-language diagnostic, the stronger statement is:

> Flat-preserving sequence semantics gives symbols real behavioral value because repeated rules no longer collapse. Compressed symbols can solve a seven-step target that no-vocabulary search cannot reach in five symbol steps. Contrastive sequence symbols beat passive symbols and the average random-symbol sweep, but the current sequence suite is still only weak positive evidence: the best random seed also solves it.

After the sequence stress-suite diagnostic, the stronger statement is:

> Longer sequence motifs make the average-random gap much larger: contrastive solves all stress motifs, passive solves none, and random averages only 1.27/5. Contrastive also uses fewer searched candidates than the best-random full-solve control on every motif. But this is still not decisive because best-of-random solves every stress motif. The next proof arena must make lucky random fragment sets fail on solved count, not just make them rare or less search-efficient.

After the same-vocabulary stress-suite diagnostic, the stronger statement is:

> Requiring one random vocabulary to transfer across every stress motif lowers random average to 7.00/25, but still does not beat the best-of-random solved-count control. Contrastive solves 25/25 with fewer searched candidates than the best random full-solve vocabulary, but the best random vocabulary uses fewer symbol tokens. This is evidence for search-effort value, not yet evidence that contrastive symbols uniquely transfer.

After the contrastive symbol-budget diagnostic, the stronger statement is:

> Simply keeping more contrastive symbols does not fix the token-count gap. A 10-symbol contrastive vocabulary still solves 25/25 with 19 symbol tokens and costs more search than the 6-symbol vocabulary. The next improvement has to change the miner or target suite, not just raise the symbol cap.

After the miner-ablation diagnostic, the stronger statement is:

> Removing transition signatures from the miner does not improve transfer compression. Trace-only contrastive is worse than transition-signature contrastive, and direct trace-frequency compression fails solved count. The next miner improvement needs a more principled causal/compositional objective, not just less state context or more frequency weighting.

After the long-fragment and role-binding diagnostics, the stronger statement is:

> More symbol capacity and longer mined traces do not fix the contrastive gap, and the hand-defined Grid-to-Descent role bridge is not uniquely justified. Enumerating bindings and selecting on target train worlds can recover a full-solve transfer binding, including across the current held-out motif families, but multiple bindings tie the train signal and the system does not yet learn binding from source-target structure.

After the train-selected random transfer diagnostic, the stronger statement is:

> The current sequence motif suite is too easy even when random vocabularies are selected on train motifs and evaluated on held-out motifs. A train-selected random vocabulary fully transfers and uses fewer split-suite symbol tokens than contrastive. Future target suites need held-out motifs that random reusable fragments do not frequently solve after train-only selection.

## Next Falsification Target

- Keep the sequence executor as the primary flat-preserving headroom path.
- Build sequence target suites that best-of-many random symbols do not solve, not just suites where random average drops or contrastive uses fewer candidates.
- Track same-vocabulary random transfer across whole suites and train-selected random transfer across held-out motifs, not just per-motif best random.
- Treat any target family where train-selected random fully transfers with fewer tokens as failed evidence for contrastive learning.
- Do not treat a larger contrastive symbol cap as a solution unless it improves solved count, token count, or search effort against best-random controls.
- Do not treat trace-only or frequency-only mining as progress unless they beat transition-signature contrastive under the same suite-level controls.
- Do not treat the current role-slot bridge as autonomous transfer; enumerate or learn bindings and report how many bindings tie or beat the hand-defined mapping.
- Require contrastive sequence symbols to beat no-vocabulary, passive, random average, best-of-random, and same-search controls on solved count or search effort.
- Continue the primary thesis only under flat-preserving execution and require contrastive symbols to beat both no-vocabulary search and the primitive priority-language upper-bound diagnostic.
- Treat this small setup as negative evidence for flat-compression transfer because the current flat primitive language is saturated at 5/8.
- If subpolicy semantics are pursued, split them into a separate subpolicy-learning thesis and require contrastive trigger predicates to beat same-fragment always-on controls, currently 5.00/8 for contrastive fragments and 6.60/8 for random fragments.
- Run many seeds and larger attempt sets.
- Remove or learn the hand-defined role-slot mapping.
- Add target domains where `s0/a0` style transfer is not obvious.
- Require contrastive symbols to improve solved count or search effort, not just token count.

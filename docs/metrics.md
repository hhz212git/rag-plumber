# Metrics

Every number RAG Plumber reports, and how it is computed. The unit is a **claim**: one atomic fact. Gold answers are
split into gold claims once and frozen in the answer key; each pipeline answer is split into answer claims when it
is scored.

**Averaging.** *Micro* metrics pool claims across questions. *Macro* metrics average per-question shares, so every
question counts equally. *Per answer* metrics count answers. Every metric is reported with its question count.

**The reference persona.** A question can have one gold answer per persona. The reference persona's answer (the most
complete one) is used for retrieval metrics and for answer-claim correctness; claim recall uses each persona's own
gold claims.

## Gold-claim verdicts and labels

Each gold claim gets four yes/no verdicts. A retrieval verdict is yes when at least one chunk supports the claim on
its own.

| Verdict | Yes when |
| --- | --- |
| in corpus | the corpus probe finds a supporting chunk (search the whole store with the claim, judge the top N hits) |
| in candidates | a candidate chunk supports it |
| in final chunks | a final chunk supports it |
| answered | the answer supports it |

The verdicts reduce to exactly one label per claim:

| Label | Rule | Failure point (Barnett et al., 2024) |
| --- | --- | --- |
| `missing_from_corpus` | not in corpus | FP1 Missing content |
| `not_retrieved` | in corpus, not in candidates | FP2 Missed the top-ranked documents |
| `dropped_at_consolidation` | in candidates, not in final chunks | FP3 Not in context |
| `retrieved_not_used` | in final chunks, not answered | FP4 Not extracted, FP7 Incomplete |
| `answered` | in final chunks and answered | |
| `answered_from_model` | not in final chunks, yet answered | |

## Answer-claim labels

|  | Supported by the final chunks | Not supported |
| --- | --- | --- |
| **Matches the reference** | `grounded` | `self_knowledge` |
| **Not in the reference** | `noise` | `hallucination` |

A refusal (an answer that opens with the configured refusal sentence) has no answer claims and is counted separately.

## Stage metrics

| Metric | Stage | Definition | Averaging |
| --- | --- | --- | --- |
| Missing content (upper bound) | Corpus | Reference gold claims the probe can't find | Micro |
| Probe sensitivity | Corpus | Reference gold claims in the candidates that the probe also finds | Micro |
| Context recall @K | Candidates | Reference gold claims supported by a candidate | Micro |
| Context recall @final | Final chunks | Reference gold claims supported by a final chunk | Micro |
| Consolidation loss | Final chunks | Reference gold claims in the candidates but not in the final chunks | Micro |
| Evidence recall @K, @final | Candidates, final chunks | Labelled evidence paragraphs found in a candidate or final chunk: one chunk holds at least 60% of the paragraph's content words (datasets with evidence, such as Qasper; no judge) | Micro |
| Chunk precision | Final chunks | Final chunks judged relevant to the question and reference answer | Macro |
| Claim recall | Answer | The persona's gold claims the answer covers | Macro |
| Claim precision | Answer | Answer claims that match the reference | Macro |
| Context utilization | Answer | Gold claims in the final chunks that the answer covers | Micro |
| Grounded, noise, hallucination, self-knowledge rates | Answer | Share of answer claims with each label | Micro |
| Refusal rate | Answer | Answers that open with the refusal sentence | Per answer |
| Length compliance | Answer | Answers within the persona's sentence range | Per answer |
| Latency p50 | Answer | Median seconds per answer | Per answer |

Missing content is an upper bound: the probe can miss a claim that is in the corpus. Probe sensitivity estimates how
often that happens, using claims we already know are in the corpus because a candidate supports them.

## Counterfactual test

The counterfactual test asks, for claims lost at a stage: if that stage had done its job, would the claim have been
answered? It changes nothing in the pipeline. It has two purposes:

- **Checking the diagnosis.** A stage label says where the evidence was last seen, not that the reader would have
  used it. If putting the evidence back recovers the claim, the stage is confirmed as the cause; if not, the
  bottleneck is further downstream.
- **Estimating what a fix is worth,** as recoverable claim recall. This is a ceiling: the test supplies exactly the
  right evidence, which a real fix to the stage won't.

For each stage, a seeded sample of questions that lose at least one claim at that stage is re-asked in three arms,
with the number of final chunks held fixed:

| Arm | Context |
| --- | --- |
| counterfactual | The evidence put back. `not_retrieved`: the chunk the probe found; `dropped_at_consolidation`: the dropped candidate; both replace the lowest-ranked final chunk that supports no gold claim. `retrieved_not_used`: the supporting chunk moved to the front. |
| rerun (control) | The original context, unchanged |
| placebo (control) | The same slots filled with chunks from other questions that support none of this question's claims, or a non-supporting chunk moved to the front |

| Metric | Definition |
| --- | --- |
| Recovery rate | Target claims the counterfactual answer covers, as a share of the stage's lost claims in the sample |
| Net recovery | Recovery rate minus the rerun arm's recovery of the same claims (paired by question) |
| Collateral loss | Claims covered before that the counterfactual answer drops, minus the placebo arm's rate |
| Recoverable claim recall | A ceiling on micro claim recall if the stage were fixed: current recall + (stage's lost claims / all gold claims) × net recovery |

`missing_from_corpus` can be tested with a synthetic chunk that states the claim, but that favours recovery, so it
is off by default and reported separately as an upper bound.

## Causes within a stage

Each lost claim gets one or more rule-based causes, or `unexplained`. Causes are heuristics; thresholds are config
settings under `causes`.

| Stage | Cause | Rule |
| --- | --- | --- |
| `not_retrieved` | `near_miss` | The chunk the probe found ranks between K and `near_miss_depth` × K when the question is searched deeper |
| `not_retrieved`, `missing_from_corpus` | `chunk_boundary_split` | No single chunk supports the claim, but a chunk joined with its same-document neighbour does |
| `not_retrieved` | `vocabulary_gap` | The question shares few content words with the chunk the probe found (overlap below `vocab_gap`) |
| `missing_from_corpus` | `absent` | No chunk or neighbour pair supports the claim |
| `dropped_at_consolidation` | `redundancy_penalty` | The dropped chunk is a same-document neighbour of a selected chunk |
| `dropped_at_consolidation` | `rank_cutoff` | The dropped chunk ranked within `rank_cutoff_window` places below the final k |
| `retrieved_not_used` | `mid_context` | The supporting chunk sits in the `mid_context` positions of the context |
| `retrieved_not_used` | `length_cap` | The answer is at the persona's sentence limit |
| `retrieved_not_used` | `distractors` | The share of final chunks judged relevant is at or below `distractor_precision` |

## Judge report card

`judge-check` samples N gold claims and builds six test texts from each claim's gold answer. Rewrites come from the
judge and are cached, so the suite is reproducible; it is saved to `judge_suite.jsonl` for review.

| Test | Text | Right verdict |
| --- | --- | --- |
| identical | The gold answer itself | supports |
| paraphrase | Reworded, same facts | supports |
| entity_swap | The claim's key name replaced with a wrong one | does not support |
| number_swap | A number or date in the claim changed (skipped when the claim has none) | does not support |
| negation | The claim's statement reversed | does not support |
| tangent | On-topic text that does not state the claim | does not support |

The card reports accuracy per test, warns below a threshold (default 90%), and reports tangent accuracy by claim
specificity (1 = generic to 5 = names a method, number or entity). Lower accuracy on vague claims means the judge
gives credit too easily when gold claims are vague; claims scored 1 or 2 are flagged `vague` in the answer key.

A human spot check (`--export N`, then `--import`) reports raw agreement and Cohen's kappa between the judge and a
person on real verdicts.

## Uncertainty

Intervals come from a cluster bootstrap over questions: each resample draws questions with replacement and recomputes
the metric from per-question numerators and denominators, so micro and macro metrics are both handled correctly.
Comparisons between runs resample the same questions for both runs (paired). A difference "holds" when its 95%
interval excludes zero and is "within noise" otherwise. Counterfactual test intervals bootstrap over the sampled questions only.

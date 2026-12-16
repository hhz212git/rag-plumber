# RAG Plumber — Design, Spec & Task List

## Overview

RAG Plumber is an open-source Python tool that traces every fact in a gold answer through a RAG pipeline and reports the stage where it was lost. Then it tests that diagnosis: it puts the missing evidence back, re-runs the LLM, and measures how much each fix recovers. It also sorts what the answer added into noise, hallucination and self-knowledge.

**Problem.** End-to-end scores such as "answer correctness 0.72" don't say what to fix. The fact could be missing from the corpus, outside the top-K, dropped by the reranker, or ignored by the LLM. Teams often tune the prompt when the loss is upstream. And a stage label is still a guess: a fact the reranker dropped may go unused even when the LLM gets it.

**What it does.** Given a corpus, questions with gold answers, and a pipeline, it produces:

- A claim ledger: one row per gold claim and per answer claim, with a verdict at each stage.
- A stage funnel and a failure table mapped to the seven RAG failure points of Barnett et al. (2024), with a rule-based cause for each lost claim.
- A verified funnel: for a sample of questions, the share of each stage's lost claims that a counterfactual test recovers, net of control and placebo runs.
- Side-by-side comparisons of pipeline configs on the same questions, with paired bootstrap intervals.
- A judge report card that shows whether the LLM judge can be trusted on this dataset.

**Goals (v1)**

1. Attribute every gold claim to exactly one stage: missing from corpus, not retrieved, dropped at consolidation, retrieved but unused, or answered.
2. Verify those labels with a counterfactual test: put the evidence back, re-run the LLM, and report what fixing each stage recovers, with intervals.
3. Name a likely cause inside each stage, such as a near miss, a chunk-boundary split or a redundancy penalty, mostly without model calls.
4. Classify every answer claim by two verdicts: matches the reference, and supported by the final chunks.
5. Compare configs fairly: same questions, paired resampling, intervals on every difference.
6. Keep experiments cheap: cache every judge verdict, resume any run, replay retrieval changes without new LLM calls, and run the counterfactual test on only a sample.
7. Plug into any single-shot retrieve-then-read pipeline through a three-method adapter; ship a LangChain adapter.

**Non-goals (v1)**

- Not a RAG framework, a hosted service or a leaderboard.
- No agents, query rewriting or multi-hop loops; those break the one-pass stage model.
- No annotation UI; the answer key is reviewed as a file.

**Done when.** One command reproduces the verified funnel on a public dataset, the MMR case study runs from saved candidates, CI passes, and the README leads with the funnel figure.

## Core concepts

The unit of analysis is a claim: one atomic fact. Gold answers are split into gold claims once and frozen in an answer key; each RAG answer is split into answer claims at scoring time.

**Pipeline stages.** v1 models a single-shot pipeline with four stages, each mapped to the failure points of Barnett et al. (2024):

| Stage | What it holds | Failure point it exposes |
| --- | --- | --- |
| Corpus | Every chunk in the vector store | FP1 Missing content |
| Candidates | The top-K chunks by similarity (default K = 20) | FP2 Missed the top-ranked documents |
| Final chunks | The chunks the consolidator or reranker passes to the LLM | FP3 Not in context |
| Answer | The LLM's response for one persona | FP4 Not extracted, FP5 Wrong format, FP6 Incorrect specificity, FP7 Incomplete |

The adapter must make the final chunks a subset of the candidates. If a selector adds a chunk from outside, it is appended to the candidates so the stages stay nested.

**Gold-claim verdicts.** Each gold claim gets four yes/no verdicts: in corpus, in candidates, in final chunks, covered by the answer. A retrieval verdict is yes when at least one chunk supports the claim on its own.

**Gold-claim stage label.** The four verdicts reduce to one label, so every claim lands in exactly one bucket:

| Label | Rule | What to fix |
| --- | --- | --- |
| missing\_from\_corpus | not found by the corpus probe | Data coverage |
| not\_retrieved | in corpus, not in candidates | Embeddings, chunking, query |
| dropped\_at\_consolidation | in candidates, not in final chunks | Selector, reranker, final k |
| retrieved\_not\_used | in final chunks, not covered by the answer | Prompt, model, context order |
| answered | in final chunks and covered | Nothing |
| answered\_from\_model | not in final chunks, yet covered | Grounding risk; check the source |

**Answer-claim labels.** Each answer claim gets two verdicts: matches the reference answer, and supported by the final chunks. Together they give four labels:

|  | Supported by chunks | Not supported by chunks |
| --- | --- | --- |
| Matches the reference | grounded | self\_knowledge |
| Not in the reference | noise | hallucination |

A refusal (the answer opens with the configured refusal sentence) has no answer claims and is counted separately.

**Personas.** A question can have one gold answer per persona, for example engineering and marketing. One persona's gold answer is the reference: the most complete one, used for retrieval checks and answer-claim correctness. Claim recall uses each persona's own gold claims.

**Corpus probe.** "In corpus" is tested by searching the whole store with the claim text, then asking the judge about the top N hits one at a time. A miss is an upper bound on missing content, so the probe's sensitivity is reported beside it: the share of claims already found in the candidates that the probe also finds.

## Verified attribution: the counterfactual test

A stage label is a diagnosis; the counterfactual test checks it. For a sample of questions, RAG Plumber fixes the stage's output, runs the rest of the pipeline (retrieval and selection need no LLM call; the reader runs once per stage), and counts how many lost claims the answer now covers, and where the rest were lost again. This is the feature none of the existing tools or similar repos has: they label where a fact was lost, but none shows that fixing that stage would recover it.

### Evidence put back, by stage

| Label | Evidence put back | Recovered means | Not recovered means |
| --- | --- | --- | --- |
| missing\_from\_corpus | Add a chunk with the fact to the index: two neighbouring chunks joined for a split fact; the claim's own text, as a best case, only with `synthetic_chunks` | Chunking or coverage was the cause | Lost again at the retriever, the consolidator or the reader |
| not\_retrieved | Put the chunk the corpus probe found first among the candidates; the consolidator then selects | Retrieval was the cause | Lost again at the consolidator or the reader |
| dropped\_at\_consolidation | Swap the dropped supporting candidate back in | The selector was the cause | A reader problem hidden behind a retrieval label |

### Protocol

1. **Sample.** Draw n questions (default 30, seeded) that lose at least one claim at the stage under test, stratified by stage.
2. **Fix the stage and run the rest.** Keep k fixed. Vector store: the chunk is scored against the question with the pipeline's embedder, slotted into the candidates where it ranks and the list cut back to k; a joined chunk replaces its two parts. Retriever: the chunk goes first and the lowest-ranked candidate that supports no gold claim drops out. Both then go through the pipeline's own consolidator. Consolidator: the supporting chunk replaces the lowest-ranked final chunk that supports no gold claim, and the order is otherwise unchanged. retrieved\_not\_used isn't tested: the evidence was already in the reader's context, and a better reader means changing the reader itself, which no change to its context can stand in for.
3. **Batch.** All claims a question loses at one stage share one counterfactual context, so the cost is one LLM call per question per stage.
4. **Run two controls per sampled question.** A control re-run asks again with the original context, which measures run-to-run noise. A placebo swap inserts an irrelevant chunk the same way, which measures the disruption any swap causes.
5. **Re-score.** Counterfactual, control and placebo answers go through the same scorer and verdict cache.
6. **Report recovery and side effects** with intervals from a bootstrap over the sampled questions.

### Counterfactual test metrics

| Metric | Definition |
| --- | --- |
| Recovery rate | Lost claims the counterfactual answer now covers, as a share of the stage's lost claims in the sample |
| Net recovery | Recovery rate minus the control re-run's recovery of the same claims |
| Collateral loss | Claims covered before that the counterfactual answer drops, minus the placebo's rate |
| Recoverable claim recall | Claim recall if the stage were fixed: current recall + the stage's lost claims × net recovery, over all gold claims |

Recoverable claim recall turns the funnel into a priority list: it says what fixing each stage is worth, in the same units as the headline metric.

### Cause within a stage

Each lost claim also gets one or more rule-based causes, most with no model calls. The counterfactual test then checks the most common causes on the sample.

| Stage | Cause | Rule | Model calls |
| --- | --- | --- | --- |
| Not retrieved | Near miss | The supporting chunk ranks between K and 3K in a deeper search | None (one extra search) |
| Not retrieved | Chunk-boundary split | No single chunk supports the claim, but a chunk joined with its neighbour does | Judge, on neighbour pairs |
| Not retrieved | Vocabulary gap | Low lexical and embedding similarity between the question and the supporting chunk | None |
| Dropped at consolidation | Redundancy penalty | The dropped chunk is a same-document neighbour of a selected chunk | None |
| Dropped at consolidation | Rank cutoff | The dropped chunk ranked just below the final k | None |
| Retrieved but unused | Mid-context | The supporting chunk sits in the middle positions of the context | None |
| Retrieved but unused | Length cap | The answer is at the persona's sentence limit | None |
| Retrieved but unused | Distractors | Most final chunks are judged irrelevant | None (reuses verdicts) |

Thresholds are config settings, and every cause is labelled a heuristic.

## Architecture

The tool runs in four steps; reports never call a model, and the counterfactual test calls the RAG LLM only on a sample.

Four steps: **generate** (pipeline adapter writes run records; RAG LLM calls), **score** (answer key + judge verdicts, cached), **report** (claim ledger, verified funnel, comparisons; no model calls) and **verify** (the counterfactual test, RAG LLM calls on a sample).

Generate writes run records once. Scoring pays only for verdicts not yet in the cache. Replay and reports read saved files, so trying a new selector costs no RAG LLM calls. The counterfactual test reads the claim ledger, re-asks sampled questions with the evidence put back, and sends the answers through the same scorer.

## Spec

Everything is driven by two inputs (a dataset file and a YAML config) and two small adapters (pipeline and judge). Every output is a plain file under `runs/`.

### Dataset format

One JSON object per line:

```json
{"qid": "q017",
 "question": "Which retriever does RAG use as its non-parametric memory?",
 "gold": {"engineering": "RAG uses Dense Passage Retriever (DPR) ...",
          "marketing": "RAG looks up passages with a pretrained retriever ..."},
 "reference": "engineering",
 "evidence": ["paper_12#p4"]}
```

- `qid` and `question` are required. `gold` needs at least one persona.
- `reference` names the persona whose gold answer is the full reference. Default: the first key.
- `evidence` is optional. When a dataset has labelled evidence passages (Qasper does), retrieval can be scored by passage match, without the judge.

Corpus chunks carry `doc_id`, `chunk_id`, `source` and `text`. Loaders turn a folder, a list of URLs or a Hugging Face dataset into chunks.

### Config

```yaml
name: sim_k5
dataset: data/qasper_dev_100.jsonl
corpus:
  loader: qasper
  chunking: {size: 1000, overlap: 150}
pipeline:
  adapter: langchain
  embedding: multi-qa-mpnet-base-dot-v1
  vector_store: qdrant_memory
  candidates_k: 20
  selector: {type: similarity, k: 5}    # or {type: mmr, k: 5, lambda: 0.5}
  personas:
    engineering: prompts/engineering.txt
    marketing: prompts/marketing.txt
  llm: {provider: openai_compatible, model: command-a-03-2025, temperature: 0}
  refusal: "I don't know based on the available documents."
judge:
  provider: hf_local                    # or openai_compatible (Ollama, vLLM)
  model: Qwen/Qwen2.5-7B-Instruct
  quantize: 4bit
  prompt_version: v1
probe: {k: 20}
counterfactual:
  sample: 30                            # questions per stage
  stages: [missing_from_corpus, not_retrieved, dropped_at_consolidation]
  synthetic_chunks: false               # vector store: also test facts no chunk holds, using the claim's text (a best case)
  controls: [rerun, placebo]
  seed: 7
causes:
  near_miss_depth: 3                    # search to 3 × K for near misses
  mid_context: [2, 4]                   # positions counted as mid-context, of k = 5
output_dir: runs/
```

Configs are validated with pydantic. A run stores its resolved config and a hash of it, so results never drift from settings.

### Adapters

```python
class Pipeline(Protocol):
    def candidates(self, question: str, k: int) -> list[Chunk]: ...
    def select(self, question: str, candidates: list[Chunk]) -> list[Chunk]: ...
    def answer(self, question: str, chunks: list[Chunk], persona: str) -> str: ...

class Judge(Protocol):
    model_id: str
    def ask_json(self, system: str, user: str, max_new_tokens: int = 256) -> dict | None: ...

class Store(Protocol):
    def search(self, text: str, k: int) -> list[Chunk]: ...
```

Splitting `candidates` from `select` is what makes stage attribution, offline replay and the counterfactual test possible: the counterfactual test calls answer with an edited chunk list. `ask_json` repairs malformed JSON (for example, stray LaTeX backslashes) and retries once.

### Judge checks

| Check | Question to the judge | Calls |
| --- | --- | --- |
| extract | Split this text into atomic, standalone claims | 1 per gold answer (once) + 1 per answer |
| supports | Does this text state or clearly imply the claim? | 1 per claim-text pair, cached |
| relevant | Does this chunk hold information needed for the reference answer? | 1 per final chunk |

Retrieval checks run `supports` one chunk at a time and stop at the first yes. Answer checks run it against the whole answer, the reference answer, or the joined final chunks. Prompts live in versioned text files; the version is part of every cache key.

### Outputs

```text
runs/<config-name>/
  manifest.json          resolved config, config hash, git SHA, package and model versions
  run.jsonl              per question: candidates, final chunks, answers, latencies
  scores.jsonl           per question: raw verdict lists
  gold_ledger.parquet    qid, persona, claim_id, claim, in_corpus, in_candidates, in_final, answered, label, causes
  answer_ledger.parquet  qid, persona, claim_id, claim, matches_reference, supported, label, refused
  counterfactual.jsonl   per sampled question and stage: counterfactual, control and placebo contexts and answers
  counterfactual_ledger.parquet  qid, persona, stage, claim_id, arm (counterfactual, control, placebo), covered_after, was_covered
  summary.json           every metric below, plus the counterfactual test metrics
cache/verdicts.sqlite    shared by all runs
keys/<dataset>.json      the frozen answer key, with a review flag per claim
```

### Metrics

Micro metrics pool claims across questions; macro metrics average per-question shares.

| Metric | Stage | Definition | Averaging |
| --- | --- | --- | --- |
| Missing content (upper bound) | Corpus | Reference gold claims the probe can't find | Micro |
| Probe sensitivity | Corpus | Claims in the candidates that the probe also finds | Micro |
| Context recall @K | Candidates | Reference gold claims supported by a candidate | Micro |
| Context recall @final | Final chunks | Reference gold claims supported by a final chunk | Micro |
| Consolidation loss | Final chunks | In candidates but not in final chunks | Micro |
| Chunk precision | Final chunks | Final chunks judged relevant | Macro |
| Claim recall | Answer | Persona gold claims covered by the answer | Macro |
| Claim precision | Answer | Answer claims that match the reference | Macro |
| Context utilization | Answer | Claims in final chunks that the answer covers | Micro |
| Hallucination, noise, self-knowledge | Answer | Share of answer claims with each label | Micro |
| Refusal rate | Answer | Answers that open with the refusal sentence | Per answer |
| Length compliance | Answer | Answers within the persona's sentence range | Per answer |
| Latency p50 | Answer | Median seconds per answer | Per answer |

Counterfactual test metrics (recovery rate, net recovery, collateral loss, recoverable claim recall) are defined under Verified attribution.

### CLI

```bash
ragplumber keys build   --dataset data/qasper_dev_100.jsonl      # extract and freeze gold claims
ragplumber probe        --config configs/sim_k5.yaml             # corpus coverage of the answer key
ragplumber run          --config configs/sim_k5.yaml             # generate answers (RAG LLM calls)
ragplumber score        --config configs/sim_k5.yaml             # judge verdicts (cached, resumable)
ragplumber causes       --config configs/sim_k5.yaml             # rule-based cause per lost claim
ragplumber counterfactual --config configs/sim_k5.yaml --sample 30 # counterfactual test with control and placebo runs
ragplumber replay       --from runs/mmr_k5 --selector similarity:k=5   # new selector, saved candidates
ragplumber report       runs/mmr_k5 runs/sim_k5                  # verified funnel, failure table, comparison, HTML
ragplumber judge-check  --dataset data/qasper_dev_100.jsonl --n 25   # judge report card
```

Every command accepts `--dry-run`, which prints the expected number of LLM and judge calls before spending anything. The same functions are importable for notebook use.

## Cost and reproducibility

Model calls happen once; everything downstream replays from saved files. That keeps experiments affordable under API call limits, and it is the property to protect.

**Three cost tiers**

| Step | Model calls | Rerun cost |
| --- | --- | --- |
| `run` | RAG LLM: questions × personas | Zero for questions already in `run.jsonl` |
| `score`, `probe`, `keys build` | Judge only | Zero for verdicts already in the cache |
| `report` | None | Seconds |

**Verdict cache.** Every judge verdict is stored in SQLite under a SHA-256 key of check type, judge model id, prompt version and both texts. A new config pays only for claim-text pairs it hasn't seen. Changing the judge model or a prompt changes the key, so stale verdicts are never reused.

**Resume.** Each step appends one row per question and skips qids already written. A crash or a Colab disconnect costs at most one question.

**Replay.** A selector that only chooses among saved candidates (similarity top-k, MMR with any lambda, a different final k) is evaluated from `run.jsonl` with no RAG LLM calls. Replay reports the retrieval-stage metrics; answer metrics need a real `run`.

**Dry run.** `--dry-run` prints an upper bound per question before any spend:

- RAG LLM calls = personas.
- Judge calls ≤ answer extractions (personas) + recall checks (persona gold claims) + 2 × answer claims + chunk relevance (final k) + retrieval checks (reference claims × candidates, early stop) + probe checks (reference claims × probe k, early stop, once per dataset).
- Counterfactual test: RAG LLM calls = sampled questions × stages × 3 arms (counterfactual, control, placebo); judge calls = the same per-answer checks for each new answer. At the defaults (30 questions, 3 stages) that is up to 270 RAG LLM calls, so `--dry-run` prints it before anything runs.
- Cached pairs are subtracted, so a rerun prints close to zero.

**Determinism.** Temperature 0 for both models, fixed seeds for sampling and bootstrap, pinned model revisions, and a `manifest.json` with versions and the git SHA. Two runs with the same manifest should give the same ledger.

## Trust: judge validation and uncertainty

Every number in a report ships with two checks: a judge report card for the dataset, and a 95% interval on every difference between configs.

### Judge report card

`judge-check` samples N gold claims (default 25) and builds test texts from each claim's gold answer:

| Test | How the text is made | Expected verdict |
| --- | --- | --- |
| Identical | The gold answer itself | yes |
| Paraphrase | Reworded, same facts | yes |
| Entity swap | The claim's key name replaced with a plausible wrong one | no |
| Number swap | A number or date in the claim changed | no |
| Negation | The claim's statement reversed | no |
| Tangent | On-topic text that does not state the claim | no |

The report card shows accuracy per test with counts, and warns when any test falls below a threshold (default 90%). Rewrites come from the judge model with a fixed seed and are saved, so the suite is reproducible and reviewable.

**Vague claims.** Each gold claim gets a specificity score from 1 (generic) to 5 (names a method, number or entity), set by the judge and checkable by hand. The report card shows tangent-test accuracy by specificity bucket. That tests a common weakness: a judge gives credit too easily when gold claims are vague. Claims scored 1 to 2 are flagged in the answer key for review.

**Human spot check.** `judge-check --export 50` writes 50 random verdicts to CSV with empty label columns. Once labelled, `--import` reports agreement and Cohen's kappa.

### Uncertainty

- Comparisons are paired: both configs answer the same questions, so differences are computed per question.
- Intervals come from a cluster bootstrap over questions: resample qids with replacement, recompute both configs' metrics on the resample, keep the difference. Claims stay with their question, which is correct for micro metrics too.
- Defaults: 2,000 resamples, fixed seed, 95% percentile interval.
- The comparison table marks each difference as "holds" (interval excludes zero) or "within noise".
- The report states the question count beside every metric. On 75 questions, a 0.03 change in claim recall may not hold; the tool should say so, not hide it.

Counterfactual test estimates come from a sample, so their intervals bootstrap over the sampled questions and the report prints the sample size beside each one. Net recovery subtracts the control re-run, so a stage only gets credit for recoveries that re-asking alone would not produce.

## Repo layout, stack and testing

A small installable package with one module per pipeline step, heavy dependencies behind optional extras, and tests that run in seconds without a GPU.

```text
rag-plumber/
  src/ragplumber/
    config.py            pydantic models for the YAML config
    data.py              dataset loading, answer key build and review flags
    corpus/              loaders (folder, URLs, Hugging Face), chunking, stores
    pipelines/           base.py (Protocol), langchain.py
    judges/              base.py, hf_local.py, openai_compatible.py, prompts/*.txt
    cache.py             SQLite verdict cache
    generate.py          run: candidates, final chunks, answers
    score.py             verdicts per question
    probe.py             corpus coverage
    replay.py            new selectors over saved candidates
    ledger.py            verdicts to gold and answer ledgers with labels
    causes.py            rule-based cause per lost claim
    counterfactual.py    counterfactual test: sampling, counterfactual contexts, control and placebo arms
    metrics.py           every metric in the Spec table, plus counterfactual test metrics
    stats.py             paired cluster bootstrap
    validate_judge.py    report card, specificity, human spot check
    report/              verified funnel, failure table, comparison, HTML template
    cli.py               typer entry point
  configs/               example configs (mmr_k5, sim_k5, mmr_k8)
  examples/              quickstart notebook with a Colab badge
  results/               small saved runs that rebuild the README figures
  tests/                 unit and end-to-end tests with fakes
  docs/                  design.md (this doc), metrics.md
  pyproject.toml  README.md  LICENSE  CITATION.cff
```

**Stack**

| Need | Choice | Why |
| --- | --- | --- |
| Language and packaging | Python 3.11, uv, pyproject.toml | Fast installs; one lockfile |
| Config | pydantic v2 | Validated configs, clear errors |
| CLI | typer | Small, typed commands |
| Tables and ledgers | pandas + pyarrow (Parquet) | Standard and fast |
| Cache | sqlite3 (standard library) | No server; one file |
| Pipeline extra `[langchain]` | langchain, langchain-qdrant, sentence-transformers | A common open-source RAG stack |
| Local judge extra `[local-judge]` | transformers, accelerate, bitsandbytes | Qwen2.5-7B in 4-bit on a T4 |
| Remote models | httpx to any OpenAI-compatible endpoint | Covers Ollama, vLLM and hosted APIs |
| Figures and report | matplotlib, jinja2 | Static PNGs for the README, one HTML file |
| Quality | ruff, pytest, pre-commit, GitHub Actions | Lint and tests on every push |
| License | MIT | Simple and permissive |

**Testing**

- `FakeJudge` answers `supports` by normalized substring match; `FakePipeline` returns fixed chunks and answers by copying sentences from them. Unit and end-to-end tests run on a toy dataset of three questions with known labels, no GPU or network.
- Label tests: every gold claim gets exactly one label; the six labels sum to the claim count.
- Funnel invariant: in corpus ≥ in candidates ≥ in final chunks, for every question.
- Metric tests: hand-computed values for micro and macro averaging on the toy data.
- Counterfactual tests: with `FakePipeline`, inserting a supporting chunk recovers its claim; the placebo recovers nothing; k stays fixed; a fixed seed draws the same sample.
- Cause tests: one toy claim per cause, each detected by its rule and no other.
- Cache tests: a second `score` makes zero judge calls; changing `prompt_version` invalidates.
- Bootstrap tests: identical configs give an interval centred on zero; a fixed seed gives identical intervals.
- One slow, opt-in test (`pytest -m gpu`) runs the real judge on five questions.

## Data, licensing and publishing guardrails

The repo uses public data only, and never redistributes documents it is not licensed to share.

**Primary dataset: GenAI RAG.** 75 questions with gold answers for two personas (engineering and marketing) over 36 arXiv papers on RAG and LLMs, 10 Wikipedia pages, 9 blog posts and 5 enterprise RAG pages (about 4,600 chunks), from the UC Berkeley MIDS DATASCI 267 final project and published with the instructor's permission. The questions ship with the package; `ragplumber prepare genai-rag` downloads the documents, since they are not ours to redistribute. Two personas mean the persona features are tested on real data, not only on the toy.

**Second dataset: Qasper.** [Qasper](https://huggingface.co/datasets/allenai/qasper) has 5,049 questions over 1,585 NLP papers, answered by NLP practitioners, under CC BY 4.0. It labels evidence paragraphs, so retrieval can also be scored without the judge. `ragplumber prepare qasper` builds a fixed, seeded sample of 100 dev questions and their papers.

**Second dataset (MMR study, later):** a corpus of short documents, so the study can test whether MMR only hurts on long ones. Candidates are picked and their licenses checked in M8.

**Rules**

- [ ] Commit loaders and document IDs, not documents. Qasper text may be redistributed with attribution; blog posts and PDFs may not.
- [ ] Check the license of each model the examples download, such as the judge model.
- [ ] Keep API keys in environment variables, add `.env` to `.gitignore`, and run a secret scanner in pre-commit.

## Task list

Nine milestones, in order; M0 to M3 give a working tool on public data, M4 and M5 add replay and the counterfactual test, and M6 to M8 make it worth sharing. Sizes are rough: S is an evening, M a weekend, L two weekends.

### M0 · Repo setup (S)

- [ ] Reserve rag-plumber: create the GitHub repo and register the PyPI name.
- [ ] Create the private repo with the layout above, `pyproject.toml`, MIT license and `.gitignore` (`.env`, `runs/`, `cache/`, `data/`).
- [ ] Set up uv, ruff, pytest, pre-commit with a secret scanner, and a GitHub Actions workflow.
- [ ] Add this design doc as `docs/design.md`.

Done when: CI runs lint and an empty test suite green on every push.

### M1 · Port the core (M)

- [ ] `config.py`: pydantic models for the YAML config.
- [ ] `data.py`: load the JSONL dataset; build and freeze the answer key with a review flag per claim.
- [ ] `judges/`: `Judge` protocol, `hf_local` (Qwen2.5-7B, 4-bit), `openai_compatible`; JSON repair and one retry.
- [ ] `judges/prompts/`: extract, supports and relevant prompts as versioned text files.
- [ ] `cache.py`: SQLite verdict cache keyed by check, model, prompt version and texts.
- [ ] `pipelines/`: `Pipeline` protocol and the LangChain adapter with `candidates`, `select` and `answer`.
- [ ] `generate.py` and `score.py`: port `generate_run` and `score_run`, resume-safe, writing `run.jsonl` and `scores.jsonl`.
- [ ] `FakeJudge`, `FakePipeline` and the three-question toy dataset.

Done when: `run` and `score` complete on the toy dataset with fakes, and a second `score` makes zero judge calls.

### M2 · Ledger and metrics (M)

- [ ] `probe.py`: corpus probe plus probe sensitivity.
- [ ] Per-chunk retrieval checks with early stop for candidates and final chunks.
- [ ] `ledger.py`: gold and answer ledgers with the six gold labels and four answer labels.
- [ ] `metrics.py`: every metric in the Spec table, micro and macro as defined.
- [ ] Tests: one label per claim, funnel invariant, hand-computed metric values.

Done when: the parity check matches and all label and metric tests pass.

### M3 · Public quickstart on Qasper (M)

- [ ] Qasper loader: a seeded sample of 100 dev questions and their papers; one persona, plus evidence IDs.
- [ ] Evidence-based retrieval scoring as a judge-free cross-check of context recall.
- [ ] Example configs `mmr_k5`, `sim_k5` and `mmr_k8`.
- [ ] `cli.py` with `keys build`, `probe`, `run`, `score` and `--dry-run`.
- [ ] End-to-end run of `mmr_k5` on the 100 questions; note the wall time and call counts.
- [ ] Quickstart notebook with a Colab badge.

Done when: a fresh clone runs the quickstart end to end on a free Colab T4 by following the README alone.

### M4 · Replay and paired comparison (M)

- [ ] `replay.py`: re-pick final chunks from saved candidates for any selector; retrieval metrics only.
- [ ] `stats.py`: paired cluster bootstrap with 2,000 resamples, fixed seed and a "holds" or "within noise" flag.
- [ ] `report` comparison table for two or more runs.
- [ ] Tests: identical configs give an interval around zero; fixed seed gives identical output.

Done when: `replay` runs `sim_k5` and `mmr_k8` from the `mmr_k5` run with no RAG LLM calls, and the comparison prints intervals.

### M5 · Verified attribution (M)

- [ ] `causes.py`: the eight rule-based causes, thresholds from config, several causes per claim allowed.
- [ ] `counterfactual.py`: seeded, stage-stratified sampling of questions with lost claims.
- [ ] Counterfactual contexts per stage, keeping k fixed and replacing the lowest-ranked chunk that supports no gold claim.
- [ ] Control re-run and placebo swap arms; all three arms re-scored through the cached scorer.
- [ ] Counterfactual test metrics: recovery rate, net recovery, collateral loss, recoverable claim recall, each with a bootstrap interval and the sample size.
- [ ] `causes` and `counterfactual` CLI commands, both with `--dry-run` call counts.
- [ ] Tests: the counterfactual arm recovers on the toy data, placebo recovers nothing, one toy claim per cause.
- [ ] Run the counterfactual test on the Qasper sample from M3 and note the call count and wall time.

Done when: `counterfactual` produces net recovery per stage with intervals on the Qasper sample, and the placebo arm's recovery is reported beside it.

### M6 · Judge report card (M)

- [ ] Generate the six perturbation tests from sampled gold claims; save them.
- [ ] Report accuracy per test with counts and a threshold warning.
- [ ] Specificity score per gold claim; tangent-test accuracy by specificity bucket; review flags on vague claims.
- [ ] `--export` and `--import` for a human spot check, with agreement and Cohen's kappa.

Done when: `judge-check` writes a report card for the Qasper sample, and the vague-claim effect is measured, whichever way it comes out.

### M7 · Reports (M)

- [ ] Verified funnel figure (PNG): claims lost and claims recovered per stage, with intervals.
- [ ] Failure table: counts and shares per label and cause, mapped to the seven failure points.
- [ ] Answer-claim 2x2 per persona.
- [ ] Single-file HTML report: summary, funnel, comparison and a per-question view of chunks, claims and verdicts.

Done when: `report` builds the HTML for two runs, and it opens offline in a browser.

### M8 · Case study and launch (L)

- [ ] MMR case study on Qasper: MMR at lambda 0.3, 0.5 and 0.7 vs similarity, final k of 5 and 8, all by replay, with intervals.
- [ ] Pick and license-check a short-document dataset; run the same study to test whether MMR only hurts long documents.
- [ ] Commit small saved results under `results/` so the README figures rebuild without a GPU.
- [ ] README: verified funnel first, a three-line pitch, quickstart, how it works, findings, limitations, citation.
- [ ] `docs/metrics.md` with every definition.
- [ ] Make the repo public, tag v0.1.0, and optionally publish to PyPI.
- [ ] Blog post, then a short LinkedIn post linking to it.

Done when: the repo is public, a stranger can reproduce the README figures from `results/`, and the post is live.

## Open questions and risks

The biggest risk is judge time on free hardware; the biggest design question is per-chunk versus whole-context support checks.

| Item | Why it matters | Current plan |
| --- | --- | --- |
| Judge time on a T4 | Per-chunk checks multiply judge calls; 100 questions may take hours | Measure in M3; early stop and caching first; offer an OpenAI-compatible judge as the fast path |
| Counterfactual confounds | Inserting a chunk changes more than the evidence: length, order, the chunk it replaces | Keep k fixed, replace the lowest-ranked chunk that supports no gold claim, and subtract the placebo arm |
| LLM run-to-run noise | Hosted models can vary even at temperature 0, so a "recovery" may be chance | The control re-run arm; net recovery subtracts it |
| Counterfactual test cost | Up to 270 RAG LLM calls at the defaults; free API tiers cap monthly calls | `--dry-run` first; smaller samples; test only the stages with the most loss |
| Missing-from-corpus counterfactual | A chunk that states the gold claim is artificial and favours recovery | Off by default; reported separately as an upper bound |
| Per-chunk vs whole-context checks | Per-chunk misses a fact split across two chunks; whole-context can't say which chunk helped | Per-chunk for retrieval stages, whole-context for answer support; the chunk-boundary cause flags split facts |
| Claim extraction quality | Bad gold claims skew every metric | Frozen, reviewable answer key; review flags on vague claims; extraction prompt tested in the report card |
| Pipelines outside v1 | Query rewriting, hybrid search and agents break the nested-stage model | Document the limit; candidates must contain the final chunks; revisit after v0.1 |
| Qasper fit | Many Qasper answers are short or yes/no, which give few claims | Sample only questions with free-form answers; report the claim count per question |
| Persona design on Qasper | Qasper has one answer style, so persona features go untested | Use GenAI RAG (two personas) as the primary dataset; one persona on Qasper |
| Name availability | rag-plumber and ragplumber had no GitHub repos and were free on PyPI on 2026-12-10; that can change before launch | Reserve both names in M0 |

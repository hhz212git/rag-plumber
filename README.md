# RAG Plumber

[![CI](https://github.com/hhz212git/rag-plumber/actions/workflows/ci.yml/badge.svg)](https://github.com/hhz212git/rag-plumber/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hhz212git/rag-plumber/blob/main/examples/quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Find where facts leak out of a RAG pipeline, then prove the fix by putting the evidence back.**

![Where gold claims are lost in a RAG pipeline, for 5 questions from the GenAI RAG benchmark](docs/img/pipeline_genai_rag.png)

*Where the gold claims of 5 questions from the GenAI RAG benchmark were lost, from the run shown in the
[web app screenshots](#the-genai-rag-benchmark). The pipeline and its failure points follow Figure 1 of
[Barnett et al. (2024)](https://arxiv.org/abs/2401.05856); each failure point counts the claims lost there, red where
some were lost and green where none were. In the report the diagram is interactive: select a failure point to list
its claims and their causes.*

Most RAG evaluators give you a score. RAG Plumber follows every fact in the gold answer through the pipeline and
tells you where it was lost: not in the corpus, not retrieved, dropped by the reranker or selector, or retrieved but
ignored by the LLM. Then it checks its own diagnosis with a **counterfactual test**: if a stage had done its job,
would the fact have reached the answer? For a sample of questions it fixes that stage's output, runs the rest of
the pipeline again, and counts how many lost facts come back, against a control rerun and a placebo swap. Nothing in
your pipeline changes. A stage only gets credit for recoveries that re-asking alone would not produce.

![The counterfactual test for the same run: what if each stage worked?](docs/img/counterfactual_genai_rag.png)

*The counterfactual test for the same run, in its own tab of the report. Each row asks what would happen if
one stage worked; its bar is the claims lost there, split by whether they reached the answer once that stage's output
was fixed, and if not, where they were lost again. Here 4 of the 6 claims the consolidator dropped still weren't used
by the reader, so the reader is the bigger problem for them.*

The output is a priority list in the units you already track. In the run above, for instance, consolidation
loses the most claims, and the counterfactual test estimates that fixing it could raise claim recall from 0.57 to
at most 0.65. That is a ceiling, since the test supplies exactly the right evidence and a real fix won't. Five
questions also give wide intervals, so run more before acting on a ranking.

## What you get

- **A pipeline diagram of where claims are lost.** Your RAG system drawn as in Figure 1 of Barnett et al. (2024),
  with the number of gold claims lost at each failure point. Select a failure point to list its claims, grouped by
  question, with their causes.
- **A claim ledger.** Every gold claim lands in exactly one stage label, and every answer claim is grounded, noise,
  hallucination or self-knowledge.
- **Verified attribution.** The counterfactual test confirms or rejects each stage as the cause, and measures
  recovery, net recovery, collateral loss and *recoverable claim recall* (a ceiling on what fixing the stage is
  worth) per stage, each with a bootstrap interval. The report gives it its own tab: what if
  each stage worked, and would the correct answer get to the user?
- **A cause inside each stage.** Rule-based and mostly free: near miss, vocabulary gap, chunk-boundary split,
  redundancy penalty, rank cutoff, mid-context, length cap, distractors.
- **Free what-ifs.** Replay a different selector (similarity, MMR with any lambda, another final k) over the saved
  candidates with no RAG LLM calls, then compare runs with paired intervals on every difference.
- **A judge report card.** Six perturbation tests show whether the LLM judge can be trusted on your data, including
  whether it gives vague claims credit too easily.
- **One HTML report** that opens offline, with a tab each for the questions and pipeline diagram, the counterfactual
  test, and the metrics, failure table and judge report card. Comparing runs adds a comparison table.
- **A web app.** `ragplumber ui` lets you pick questions, follow each step as it runs and open the dashboard, with
  checks that tell you what to set up first.

## Quickstart

### Check the install (seconds, no models)

```bash
pip install "rag-plumber @ git+https://github.com/hhz212git/rag-plumber"
ragplumber init-toy toy && cd toy
ragplumber keys build -c toy.yaml
for step in probe run score causes counterfactual judge-check; do ragplumber "$step" -c toy.yaml || break; done
ragplumber report runs/toy                 # writes runs/toy/report.html
```

The toy is a three-question test fixture with a scripted pipeline and a rule-based judge, built so every label,
cause and counterfactual test result is known in advance. It checks that the tool works; it says nothing about a real system.

### The GenAI RAG benchmark

The main example is a RAG system over **4,600 chunks** from 36 arXiv papers on RAG and LLMs, 10 Wikipedia pages,
9 blog posts and 5 enterprise RAG pages, evaluated on **75 questions with gold answers for two personas**: an
engineering team (3-5 technical sentences) and a marketing team (1-2 plain sentences). See
[the dataset card](src/ragplumber/datasets/genai_rag/README.md).

**1. Set up once.** You need Python 3.10 or newer, a reader model and a judge model.

```bash
pip install "rag-plumber[genai-rag,embeddings] @ git+https://github.com/hhz212git/rag-plumber"
ragplumber prepare genai-rag --out data/genai_rag      # downloads the documents; prints chunk counts
read -s COHERE_API_KEY && export COHERE_API_KEY         # paste the reader's key, then press Enter
```

The reader is Cohere `command-a-03-2025`; any OpenAI-compatible endpoint works if you edit the config's `llm` block.
The judge is Qwen2.5-7B-Instruct. Run it one of two ways:

| Your machine | Judge setup | Config |
| --- | --- | --- |
| Mac, or no NVIDIA GPU | `brew install ollama && brew services start ollama && ollama pull qwen2.5:7b-instruct` | `genai_rag_ollama_judge` |
| NVIDIA GPU (a free Colab T4 works; see the Colab badge) | add the `local-judge` extra to the install above | `genai_rag_final` |

**2. Run it in the web app.**

```bash
ragplumber ui            # opens http://localhost:8765 in your browser
```

The screenshots below come from a real 5-question run with the Cohere reader and the Ollama judge on a Mac.

**Choose questions.** Tick any of the 75 questions, or use search, select all or 5 at random. Click a question to see
its gold answer. A panel checks that the corpus, reader and judge are ready and shows the fix for anything that
isn't, and the run button shows the most reader and judge calls the run can make.

![Choosing 5 of the 75 questions, with the readiness checks all passing](docs/img/ui_select.png)

Only questions with gold answers can be run, so the 30 test questions without one are listed at the end but can't be
selected.

![The 30 test questions without a gold answer, greyed out and unselectable](docs/img/ui_no_gold.png)

**Follow each step.** The steps are drawn as a pipe that fills as each one completes, with live counts, a log and a
cancel button. If a step fails, its section turns red and the page says how to fix it.

![The run in progress: gold claims extracted, the corpus searched, 2 of 5 questions answered](docs/img/ui_progress.png)

**Read the dashboard.** It opens when the run finishes, in three tabs. *Questions and pipeline* lists the questions
with how many gold claims each one lost, above a diagram of the pipeline showing where they were lost (select a
failure point to list its claims). *Counterfactual Test* asks what would happen if each stage worked. *Metrics* shows
how good the answers are, with the failure table and the judge report card. Past runs stay listed and can be reopened.

![The dashboard for the finished run, with the questions and the pipeline diagram](docs/img/ui_dashboard.png)

Every step is resumable, so a failed or cancelled run continues where it stopped. Each run gets its own folder
under `runs/` with its questions and config, and the app listens on localhost only.

**3. Or run it from the command line.** The web app runs exactly these steps.

```bash
C=configs/genai_rag_ollama_judge.yaml                   # or configs/genai_rag_final.yaml with a GPU
ragplumber run -c $C --dry-run                          # call counts before spending anything
ragplumber keys build -c $C && ragplumber probe -c $C && ragplumber run -c $C && ragplumber score -c $C
ragplumber causes -c $C && ragplumber counterfactual -c $C && ragplumber judge-check -c $C
ragplumber report runs/genai_rag_ollama_judge
```

**Comparing configurations.** `genai_rag_baseline` uses MMR (5 of 20 candidates, lambda 0.5) and the original
marketing prompt; `genai_rag_final` and `genai_rag_ollama_judge` use similarity top-5 with a strict-length marketing
prompt. Compare two runs on the same questions with `ragplumber report runs/genai_rag_baseline runs/genai_rag_final`,
or test another selector with no reader calls using
`ragplumber replay -c configs/genai_rag_baseline.yaml --selector "mmr:k=5,lambda=0.8"`.

Every judge verdict is cached in SQLite, so reruns and new configurations only pay for claim-text pairs they haven't
seen.

## How it works

1. **Generate.** Your pipeline returns candidates (top-K by similarity), final chunks (what the selector or reranker
   keeps, always a subset of the candidates) and an answer per persona. Adapters exist for a simple built-in
   pipeline and LangChain; anything that implements `candidates`, `select` and `answer` works.
2. **Score.** The judge splits gold answers into atomic claims once (frozen in the answer key) and checks each claim
   against the corpus, the candidates, the final chunks and the answer. Answer claims are checked against the
   reference and the final chunks.
3. **Report.** The verdicts reduce to stage labels, metrics, causes and comparisons with no further model calls.
4. **Verify.** The counterfactual test fixes one stage's output for a seeded sample of questions and runs the rest
   of the pipeline as it is, alongside a control rerun and a placebo swap (k stays fixed). At the vector store, a chunk
   with the fact is added to the index: for a fact split across two neighbouring chunks, the two joined. It enters
   the candidates only if it ranks in the top k, then the consolidator and the reader run. At the retriever, the
   chunk the corpus probe found goes first among the candidates and the consolidator decides. At the consolidator,
   the dropped chunk goes into the final context. A claim that comes back confirms the stage as the cause; one that
   doesn't is shown where it was lost again. Nothing in your pipeline is changed. The reader isn't tested: claims
   lost there were already in its context, so no change to that context can stand in for a better reader.

| Gold-claim label | Failure point in the diagram | Meaning | What to fix |
| --- | --- | --- | --- |
| `missing_from_corpus` | FP1 Missing content | the corpus probe can't find it (an upper bound) | Data coverage |
| `not_retrieved` | FP2 Missed top ranked | in the corpus, not in the candidates | Embeddings, chunking, query |
| `dropped_at_consolidation` | FP3 Not in context | in the candidates, not in the final chunks | Selector, reranker, final k |
| `retrieved_not_used` | FP4 Not extracted, FP7 Incomplete | in the final chunks, not in the answer | Prompt, model, context order |
| `answered` | Response | in the final chunks and in the answer | Nothing |
| `answered_from_model` | Response, "from model knowledge" | in the answer but not in the final chunks | Grounding risk |

### Reading the diagram

- Each failure point shows how many gold claims were lost there and their share of all gold claims. It is red when
  some were lost, deeper red the more were lost, and green when none were.
- Each stage shows its setting from your config, such as the chunk size, the embedding model, the selector and its
  k, and the reader model.
- The counts cover one persona's gold answers at a time, starting with the reference answers; the buttons above the
  diagram switch persona.
- The response counts every gold claim that reached the answer, including those the reader supplied from its own
  knowledge with no support in the final chunks. Those count as answered, not lost; select them to see which.
- Select a failure point to list its claims by question, with cause tags such as rank cutoff or length cap, and a
  link to each question's full record in the list above the diagram.

### Reading the counterfactual test

The diagram shows the pipeline as it is; the counterfactual test, in the next tab, shows what would happen if each stage
worked. It has one row per stage it can test (the vector store, the retriever and the consolidator), following the same
persona switch. The reader has no row: its context already held the evidence, so the test has nothing to put back.

- Each bar is the claims lost at that stage, on one scale for every stage, so the longest bar is where most claims
  are lost. It is split into claims that reached the answer once the stage was fixed (green), claims that also
  reached it without the fix, on the rerun or the placebo, so the fix may not be what brought them back (hatched
  green), claims still lost, in three shades of red by where they were lost again (the retriever, the consolidator
  or the reader), and claims that weren't tested (grey). Each part shows its count when it fits; hover over it for
  the count and share.
- A claim lost again at a later stage points there: one fixed at the retriever but dropped by the consolidator is
  also a consolidator problem, and one that reached the reader's context and still wasn't used points to the reader.
- At the vector store, only facts split across two neighbouring chunks are tested by default, since the two joined are
  real text. A fact no chunk holds is tested only with `counterfactual.synthetic_chunks: true`, which adds the
  claim's own text as a chunk. That is a best case, and the row says so.
- The bar shows claim recall today and the most fixing that stage could add, net of what the rerun brings back
  anyway. That is a ceiling, since the test supplies exactly the right evidence and a real fix won't.
- With at least 5 tested questions, a stage is marked **Confirmed as a cause** when its recovery net of the rerun
  stays above zero across its bootstrap interval, and **Not confirmed** when it could be zero. With fewer, the row
  says there are too few questions to call.
- Hover over a verdict for the rule behind it. The numbers (recovery, rerun, placebo, net recovery and collateral
  loss) are under "The numbers behind it". To see individual claims, select a failure point on the diagram in the first tab.

### Reading the metrics

![The metrics section for the same run: dot rows with 95% intervals per persona, and what each persona's answers are made of](docs/img/metrics_genai_rag.png)

The diagram and the counterfactual test follow gold claims being lost; the *Metrics* tab shows how
good the answers are, including what ends up in them that shouldn't.

- The metrics are grouped by the question they answer: did the answer get the facts, can you trust what it says, did
  it follow the brief, and how well retrieval did. Each row says whether higher or lower is better.
- Each persona has its own dot (filled for the reference persona, hollow for the next), with a bar for the 95%
  interval over questions. With few questions the bars are wide, so a gap between dots that their bars overlap is
  not a difference to act on. Hover over a dot for its numbers, or over a metric's name for what it measures.
- "What the answers are made of" splits each persona's answer claims four ways: matching the reference and found in
  the context, matching it from the model's own knowledge, in the context but not the reference, and in neither (a
  hallucination).
- Every metric is still in the "All metrics" table below the section, and the answer-claim counts are under "Answer
  claims, as counts".

Every metric is defined in [docs/metrics.md](docs/metrics.md); the full design is in [docs/design.md](docs/design.md).

## Limitations

- **The judge is an LLM.** Every number inherits its errors. Run `judge-check` on your data before trusting a
  report, and spot-check verdicts by hand (`judge-check --export 50`, then `--import`).
- **Missing-from-corpus is an upper bound.** The probe can miss a claim that is in the corpus; its sensitivity is
  reported beside it.
- **Causes are heuristics.** They point at a likely reason; the counterfactual test is what verifies a stage.
- **Live web pages drift.** The corpus is rebuilt from arXiv, Wikipedia and live web pages, so a rebuild can differ
  by a few chunks from the original 4,648; `prepare genai-rag` prints both counts and keeps raw downloads so later
  rebuilds stay identical.
- **Single-shot pipelines only.** Query rewriting, multi-hop retrieval and agents break the nested-stage model.
- **Five of the seven failure points.** Wrong format (FP5) and incorrect specificity (FP6) aren't measured, so the
  diagram leaves them out.
- **Small samples are noisy.** Every metric ships with its question count and every difference with an interval.
  A change whose interval crosses zero is reported as within noise.

## Credits

The claim-level approach builds on RAGChecker (Ru et al., 2024). Stage labels map to the failure points of Barnett
et al. (2024), and the report's pipeline diagram follows their Figure 1.

The GenAI RAG questions and gold answers come from the final project of UC Berkeley MIDS DATASCI 267 (Generative
AI), published here with the instructor's permission. The corpus documents belong to their authors and are not
redistributed: `ragplumber prepare genai-rag` downloads them from arXiv, Wikipedia (CC BY-SA) and the original web
pages. Qasper (Dasigi et al., 2021, CC BY 4.0) is supported as a second dataset with `ragplumber prepare qasper`.

- Dasigi, P., Lo, K., Beltagy, I., Cohan, A., Smith, N. A., and Gardner, M. (2021). A Dataset of
  Information-Seeking Questions and Answers Anchored in Research Papers. NAACL.
- Barnett, S., Kurniawan, S., Thudumu, S., Brannelly, Z., and Abdelrazek, M. (2024). Seven Failure Points When
  Engineering a Retrieval Augmented Generation System. CAIN.
- Ru, D., et al. (2024). RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation.
  NeurIPS Datasets and Benchmarks.

To cite RAG Plumber, see [CITATION.cff](CITATION.cff). Released under the [MIT License](LICENSE).

# Hybrid RAG

Retrieval for QASPER and BEIR-SciFact, comparing a BM25 baseline, a dense (MiniLM) baseline, weighted and RRF dense + BM25 hybrids, and the hybrid reranked by a cross-encoder. Answers come from a local Ollama model and cite the chunks they used; QASPER answers are scored end to end.

## Setup

```bash
uv sync
uv add nltk scipy        # BM25 stemming and sparse scoring (skip if already in pyproject.toml)
python scripts/download_data.py
ollama serve
ollama pull llama3.2
```

`uv sync` installs the project dependencies. The download script puts QASPER v0.3 in `data/qasper/` and SciFact in `data/scifact/`. If you already have a different model pulled, set `OLLAMA_MODEL` instead of pulling `llama3.2`. Ollama is only needed for `scripts/run_qa.py` and the end-to-end answer test, not for retrieval evaluation. The MiniLM embedder and the cross-encoder are downloaded from Hugging Face on first use.

Build the embedding caches once:

```bash
python scripts/build_cache.py --dataset qasper --split validation
python scripts/build_cache.py --dataset qasper --split test      # final report
python scripts/build_cache.py --dataset scifact
```

## Quick guide for each major component

### Section 2 (Design and Implementation)

**Section 2.2 (Proposed Approach)**

*Chunking, sparse and dense scoring, fusion*
- Relevant code:

    - `src/rag/chunking.py` (`Chunk`): splits each paragraph or abstract into chunks of at most 200 MiniLM tokens, with a title/section prefix; windows of a split paragraph share one parent paragraph. 
    - `src/rag/embeddings.py` (`HuggingFaceEmbedder`): embeds chunks and queries with all-MiniLM-L6-v2 (384-d, unit-normalized). 
    - `scripts/build_cache.py`, `src/rag/cache.py`: chunk each dataset, embed, and save `chunks.jsonl` and `vectors.npy` once, so every method reads the same chunks.
    - `src/rag/retrieval/corpus.py` (`Corpus`, `unit_of`, `Corpus.scope`): shared chunked corpus; maps chunks to ranking units (QASPER paragraph, SciFact abstract); restricts a query to one paper (paper scope) or the whole corpus (global scope).
    - Sparse scoring
        - `src/rag/retrieval/bm25.py` (`BM25Index`, `make_tokenizer`): BM25 from scratch with stopwords, Porter stemming, and a sparse chunk-by-term weight matrix (k1 = 1.2, b = 0.75).
        - `src/rag/retrieval/retrievers.py` (`BM25Retriever`): scores every chunk in scope.
    - Dense scoring
        - `src/rag/retrieval/retrievers.py` (`DenseRetriever`): exact cosine similarity as a matrix product over the cached vectors; `precompute` embeds queries in batches.
    - Fusion
        - `retrievers.py::prepare_fusion`, `_normalize`, `_top_pool`: min-max normalization over each retriever's top-100 pool.
        - `retrievers.py::weighted_fusion`: alpha * dense_norm + (1 - alpha) * bm25_norm over the union of the two pools.
        - `retrievers.py::rrf_fusion`: 0.5/(K + rank_d) + 0.5/(K + rank_s), ranks within the pool only (P = 100, K = 60).
        - `retrievers.py::HybridRetriever`: wraps both fusion methods behind one `score()`.
    - Chunks to units
        - `retrievers.py::rank_units`: collapses chunk scores to paragraphs or abstracts by max score and returns the best chunk of each.

- Experimental evidence:
    - Scripts and config
        - `experiments/run_final.sh`: reruns everything. Step 1 builds the caches (`scripts/build_cache.py`) and tunes on the tune folds. Step 2 runs the frozen settings on the test sets.
        - `scripts/run_eval.py`: evaluates BM25, dense, weighted fusion and RRF on the same cached chunks. It also does the α sweep.
        - `scripts/report_tables.py`: builds Tables 1 to 4 from the result files.
    - Table 1 (retrieval quality: BM25, Dense, Weighted fusion, RRF rows; the CE rows belong to the reranking section)
        - `experiments/final_results/results_qasper_paper_test.json`
        - `experiments/final_results/results_qasper_global_test.json`
        - `experiments/final_results/results_scifact_global_final.json`
        - Field: `test`
    - Table 2 (fusion without reranking: weighted vs. BM25, weighted vs. dense, RRF vs. BM25, RRF vs. dense, weighted vs. RRF)
        - Same three files, field `paired_bootstrap_test`, entries ending in `[ndcg@10]`
    - Table 4 (indexing and scoring cost)
        - Same three files, fields `corpus.chunks`, `latency.bm25_index_build_s`, `latency.dense_score_ms_per_query`, `latency.bm25_score_ms_per_query`, `latency.query_embedding_total_s`
    - Choosing the fusion weight α (the weighted-fusion tuning curves)
        - `results_qasper_paper_val.json`, `results_qasper_global_val.json`, `results_scifact_global_final.json`
        - Fields `alpha_curve_tune` and `selected_alpha`
    - Normalization ablation (min-max vs. z-score)
        - `results_qasper_paper_val_zscore.json`, `results_scifact_global_zscore.json`


*Reranking*
- Relevant code:
  - `src/rag/retrieval/rerank.py::merge_candidates()`: merges the top `n` chunks of weighted fusion and the top `n` of RRF without duplicates; these are the Union + CE candidates.
  - `src/rag/retrieval/rerank.py::CrossEncoderReranker`: loads the cross-encoder and scores each (question, chunk with its title and section prefix) pair.
  - `src/rag/retrieval/rerank.py::RerankedHybridRetriever`: scores the candidates with the cross-encoder and gives every other chunk minus infinity, so it is never returned. `source="hybrid"` is our method; `source="weighted"` and `source="rrf"` rerank one fused list alone (ablations).
- Experimental evidence: Tables 1 and 2 (Sections 4.1 and 4.2).

*Cited generation*
- Relevant code:
  - `src/rag/generation.py::build_prompt()`: labels the five context chunks `[P1]`...`[P5]` with their section names, then gives the question and the answer rules (a yes/no answer starts with Yes or No; exactly "Unanswerable" if the passages lack the answer; otherwise a short phrase in the passages' wording) and asks for an `Answer:` line and a `Citations:` line.
  - `src/rag/generation.py::parse_answer()`: splits the reply into the answer and the cited labels, and maps each label back to its chunk id.
  - `src/rag/generation.py::answer_with_citations()`: builds the prompt, calls the LLM and parses the reply.
  - `scripts/run_qa.py::main()`: takes the five best paragraphs (each represented by its best chunk) as the context, and stores each citation with its chunk id, paper, section and text.
- Experimental evidence: Table 3 and the two examples (Section 4.3).


### Section 3 (Experimental Setup)
**Section 3.1: Benchmarks (QASPER and BEIR-SciFact**
- Relevant code:
    - `scripts/download_data.py`: fetches QASPER and SciFact.
    - `src/rag/data/qasper.py`, `src/rag/data/scifact.py`, `src/rag/data/papers.py`: load papers, questions, evidence, abstracts and test queries for both benchmarks. 
    - `src/rag/eval/tasks.py::build_qasper_queries`: builds the QASPER retrieval queries. It draws a seeded paper-level sample, splits it by paper into tune and test folds (30% tune, seed 13), and drops unanswerable questions, figure/table-only evidence, and questions with no matched evidence. Paper scope vs. global scope is set by `doc_id`.
    - `src/rag/eval/tasks.py::_EvidenceMatcher`: maps evidence text to paragraphs (see 3.3).
    - `src/rag/eval/tasks.py::build_scifact_queries`: builds SciFact queries from the train qrels (tune) and test qrels (report), keeping claims with a positive-score relevant abstract in the cache.
    - `scripts/run_qa.py::_sample_questions`: draws the 200-question QA subset (seeded sample from the test papers; keeps unanswerable questions, drops figure/table-only ones).
- Experimental evidence:
    - Split sizes, filtering counts and evidence-match rate: the `setup` field (`stats`, `evidence_match_rate`, `num_papers_sampled`, `tune_papers`, `test_papers`) in `experiments/final_results/results_qasper_paper_val.json`, `results_qasper_paper_test.json` and `results_qasper_global_test.json`; for SciFact, `setup.stats` (809 tune, 300 test) in `results_scifact_global_final.json`.
    - QA subset: `subset_stats` in `qa_results_qasper_test.json` (1,451 test questions, 62 excluded, 1,389 eligible, 200 sampled), and `qa_per_question_qasper_test.jsonl`.
    - Corpus sizes: `corpus` field in the same files (Table 4).
    - Run by: `experiments/run_final.sh` (steps 1 and 2).

**Section 3.2: Baselines (BM25 and dense**
- Relevant code: same files as *Chunking, sparse and dense scoring, fusion* in Section 2.2 (`bm25.py`, `retrievers.py::BM25Retriever` and `DenseRetriever`, `corpus.py`). Baselines use the same chunks, cache and `rank_units` as the proposed method.
- Experimental evidence:
    - Table 1, rows BM25 and Dense: field `test` in `results_qasper_paper_test.json`, `results_qasper_global_test.json`, `results_scifact_global_final.json`.
    - Cross-encoder versions of each baseline (BM25 + CE, Dense + CE), same files and field. Produced by `scripts/run_eval.py::_rerank_pass`.
    - BM25 parameters: `scripts/run_eval.py` (`--bm25-k1`, `--bm25-b`) and the `sparse` block of the config.

**Section 3.3: Metrics and Evaluation Methodology**
- Relevant code:
    - Retrieval metrics
        - `src/rag/eval/metrics.py::query_metrics`: Recall, Precision, Hit and nDCG at each k, plus MRR, over ranked units with binary (QASPER) or qrel-score (SciFact) gains.
        - `metrics.py::aggregate`: macro average over queries.
        - `metrics.py::paired_bootstrap`: mean difference with a 95% percentile CI (5,000 resamples).
    - Matching retrieved passages to ground truth
        - `tasks.py::_EvidenceMatcher`, `_paragraph_units`, `_f1`: exact normalized match, otherwise best token-F1 at or above τ = 0.9, against the paragraph text.
        - `retrievers.py::rank_units` and `corpus.py::unit_of`: map retrieved chunks to parent paragraphs or abstracts before scoring.

    - QA and provenance metrics
      - `src/rag/eval/qa_metrics.py::normalize_answer()`, `token_f1()`: lowercase the answer, remove punctuation and the articles a, an and the, then compute token F1 against one reference.
      - `src/rag/eval/qa_metrics.py::qasper_references()`: turns each annotation into one reference answer with its type (extractive, abstractive, yes/no, unanswerable).
      - `src/rag/eval/qa_metrics.py::score_prediction()`: Answer-F1 is the best token F1 over the references, counted under that reference's type; the yes/no answer and the unanswerable decision are judged against the first annotation.
      - `src/rag/eval/qa_metrics.py::aggregate_qa()`: averages the scores per method, overall and by answer type.
      - `scripts/run_qa.py::main()`: gold in context and cites gold, by comparing the five context paragraphs and the cited paragraphs with the question's gold paragraphs.
  - Experimental evidence: Table 3 (Section 4.3).

*System performance*: the time are listed under Section 4.4.

**Section 3.4 (Environment)**
No Code

### Section 4 (Evaluation)

`bash experiments/run_final.sh` reruns every experiment in this section. It chooses alpha and `n` on tuning data only (the QASPER validation tune fold and the SciFact training claims), evaluates the QASPER test split once with those settings, runs the end-to-end QA, and copies the result files the report cites to `experiments/final_results/`. The command for each single run is under [Retrieval evaluation](#retrieval-evaluation) and [End-to-end QA](#end-to-end-qa).

`python scripts/report_tables.py` turns those result files into Tables 1 to 4 and prints them as LaTeX. It only reads the saved numbers. It picks the report's columns, renames the methods as below, and marks the best values in Tables 1 and 3 and the intervals that exclude zero in Table 2. For Table 4 it divides the batched query-embedding time by the number of queries and gives the range of generation time over the first five QA methods. Add `--results-dir results` to read a fresh run instead of `experiments/final_results/`, and `--out <file>` to save the output. 

Method names in the code and result files differ from the report (QA files drop the `(alpha=...)` and `(n=...)` suffixes):

| Final report | Code and result files |
|---|---|
| Dense | `Dense (MiniLM)` |
| Weighted fusion | `Hybrid weighted (alpha=...)` |
| RRF | `Hybrid RRF` |
| BM25 + CE, Dense + CE | `BM25 + CE rerank (n=...)`, `Dense + CE rerank (n=...)` |
| Weighted + CE, RRF + CE | `Weighted + CE rerank (n=...)`, `RRF + CE rerank (n=...)` |
| Union + CE (ours) | `Hybrid + CE rerank (n=...)` |

**Section 4.1 (Retrieval Quality): Table 1**
- Relevant code:
  - `scripts/run_eval.py::main()`: loads the cached chunks and the gold evidence, runs BM25, dense, weighted fusion and RRF, chooses alpha and `n` on the tune fold (on the test split both are fixed by `--alpha` and `--rerank-n`), computes the metrics on the test fold, and writes the result files.
  - `scripts/run_eval.py::_rerank_pass()`: rescores the top `n` chunks of each list with the cross-encoder, giving the five CE rows.
  - `experiments/run_final.sh`, steps 1 and 2: chooses and freezes alpha and `n`, runs SciFact, then evaluates the QASPER test split in paper and global scope.
- Experimental evidence: `test` in `experiments/final_results/results_qasper_paper_test.json` (paper scope), `results_qasper_global_test.json` (global scope) and `results_scifact_global_final.json` (SciFact). The frozen settings are `selected_alpha` and `rerank.selected_n` in `results_qasper_paper_val.json` and `results_qasper_global_val.json`.

**Section 4.2 (Which Component Helps?): Table 2**
- Relevant code:
  - `scripts/run_eval.py::_rerank_pass()`, the `sources` dictionary: the candidates given to the same cross-encoder (the union of weighted fusion and RRF, weighted fusion alone, RRF alone, BM25, dense).
  - `scripts/run_eval.py::main()`, the `comparisons` list: the pairs of methods compared in Table 2.
  - `src/rag/eval/metrics.py::paired_bootstrap()`: the mean per-query difference between two methods, with a 95% percentile bootstrap interval (5,000 resamples).
- Experimental evidence: the `[ndcg@10]` entries of `paired_bootstrap_test` (`mean_diff`, `ci_low`, `ci_high`) in the three test files of Section 4.1.

**Section 4.3 (End-to-End QA and Provenance): Table 3 and the two examples**
- Relevant code:
  - `scripts/run_qa.py::_sample_questions()`: draws the 200 test questions with a fixed seed (13), skipping answerable questions whose only evidence is a figure or table.
  - `scripts/run_qa.py::main()`: builds the six retrievers, answers each question with each of them through `src/rag/generation.py::answer_with_citations()`, scores the answers, records whether the context and the citations contain a gold paragraph, and writes every answer with its cited chunks.
  - `src/rag/eval/qa_metrics.py`: scores the answers (see Section 3.3).
  - `scripts/run_qa.py::f1_bootstrap()`: paired bootstrap of Answer-F1 between methods.
- Experimental evidence: step 3 of `experiments/run_final.sh`. Table 3 is `metrics` in `experiments/final_results/qa_results_qasper_test.json`: F1, Extr., Abstr., Y/N, Unans., Ctx and Cite are `answer_f1`, `f1_extractive`, `f1_abstractive`, `yes_no_em`, `unanswerable_acc`, `context_has_gold_rate` and `cites_gold_rate`. The Answer-F1 intervals are `paired_bootstrap_f1`, and the F1 split by gold in context is `f1_gold_in_context` and `f1_gold_not_in_context`. The two examples come from `experiments/final_results/qa_per_question_qasper_test.jsonl` (`answer`, `citations` and `retrieved_chunk_ids` under `Hybrid + CE rerank`, and under `BM25` for the first): "what crowdsourcing platform did they use?" (paper 1911.01214) and "What type of model do they train?" (paper 1703.04009).

**Section 4.4 (System Performance): Table 4**
- Relevant code: timers in `scripts/run_eval.py::main()` (BM25 index build, query embedding, dense and BM25 scoring), in `scripts/run_eval.py::_rerank_pass()` (cross-encoder), and around retrieval and generation in `scripts/run_qa.py::main()`.
- Experimental evidence: in the three test files of Section 4.1, chunks indexed is `corpus.chunks`; BM25 index build, dense scoring and BM25 scoring are `latency.bm25_index_build_s`, `latency.dense_score_ms_per_query` and `latency.bm25_score_ms_per_query`; query embedding is `latency.query_embedding_total_s` divided by `n_queries.tune` + `n_queries.test`; CE rerank is `latency.hybrid_rerank_ms_per_query_at_max_n`, and its pairs are `rerank.pairs_per_query` under `rerank[hybrid,n=...]`. LLM generation is `generate` in `latency_ms_per_question` of `qa_results_qasper_test.json`, over the first five methods. The sixth, `Hybrid + CE rerank`, is left out: its prompt usually equals the previous method's, so Ollama answers it from its prompt cache.

**Section 4.5 (Analysis)**
- Relevant code: no new code written for this part. It reads Tables 1 to 3 and the examples of Section 4.3.


## Attribution

### Datasets
- QASPER, `scripts/download_data.py` downloads it from the official release.
- BEIR-SciFact, `scripts/download_data.py` downloads it from the BEIR release.

### Pretrained models
- Embedder: `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face.
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face, a cross-encoder trained on MS MARCO passage ranking.
- LLM: Meta `llama3.2` (3B), run locally with Ollama.

### Methods and code from other sources
- `src/rag/retrieval/bm25.py`: we wrote BM25 from scratch. The IDF follows the Lucene/BEIR variant, the stopword list is Lucene's English stopword list (copied into the file), and stemming uses NLTK's `PorterStemmer`.
- `src/rag/retrieval/retrievers.py`: Reciprocal Rank Fusion with the constant k = 60.
- `src/rag/eval/qa_metrics.py`: answer normalization, token F1 and the per-type Answer-F1 are adapted from the official QASPER evaluator (`qasper_evaluator.py`).

### AI-generated code
We used AI coding tools for several parts of the code. Section 6 of the report describes how we checked it.

We used AI coding tools (Claude Code and Codex) mainly for the evaluation and experiment code. These files are implemented with substantial AI assistance: cross-encoder reranking (`src/rag/retrieval/rerank.py`); cited answer generation and QA scoring (`src/rag/generation.py`, `src/rag/eval/qa_metrics.py`, `scripts/run_qa.py`), the rerank ablations and bootstrap comparisons in `scripts/run_eval.py`, and the scripts that run the final experiments and build the report tables (`experiments/run_final.sh`, `scripts/report_tables.py`). And every code file was at least partly AI-assisted. 

## Retrieval evaluation

`scripts/run_eval.py` runs BM25, dense, and hybrid retrieval over the same cached chunks and scores them against the gold labels. Add `--rerank` for the cross-encoder rows.

```bash
# QASPER: search within each question's paper (default)
python scripts/run_eval.py --dataset qasper --split validation --scope paper

# QASPER: harder setting, all papers pooled
python scripts/run_eval.py --dataset qasper --split validation --scope global

# BEIR-SciFact
python scripts/run_eval.py --dataset scifact

# Any of the above with cross-encoder reranking
python scripts/run_eval.py --dataset qasper --split validation --scope paper --rerank

# Final report: QASPER test split, with alpha and n fixed on validation
python scripts/run_eval.py --dataset qasper --split test --scope paper --tune-frac 0 --alpha 0.7 --rerank --rerank-n 20 --tag test
python scripts/run_eval.py --dataset qasper --split test --scope global --tune-frac 0 --alpha 0.5 --rerank --rerank-n 30 --tag test
```

Useful options:

| Flag | Default | Purpose |
|---|---|---|
| `--num-papers N` | all | Seeded random sample of QASPER papers |
| `--seed` | 13 | Seed for paper sampling and the bootstrap |
| `--tune-frac` | 0.3 | Fraction of sampled papers used to choose alpha |
| `--alpha-grid` | 0.0 to 1.0 by 0.1 | Alpha values swept for weighted fusion |
| `--alpha` | none | Fix alpha (chosen on validation) instead of choosing it on the tune fold; used with `--tune-frac 0` on the test split |
| `--norm` | `minmax` | Score normalisation: `minmax` or `zscore` |
| `--pool` | 100 | Candidates taken from each retriever before fusion |
| `--bm25-field` | `text` | `text` (with title/section prefix) or `body` |
| `--tau` | 0.9 | Token-F1 threshold for fuzzy evidence matching |
| `--tag` | none | Suffix for output filenames |
| `--cache-dir` | from config | Load a specific cache directory directly |
| `--rerank` | off | Add the cross-encoder rows |
| `--rerank-n` | 10 20 30 | Candidates taken from each fusion list; chosen on the tune fold |
| `--rerank-model` | from config | Cross-encoder to load (`rerank.model`, default `cross-encoder/ms-marco-MiniLM-L-6-v2`) |

### Methods

- **BM25**: Okapi BM25 implemented from scratch (`src/rag/retrieval/bm25.py`). Lowercase alphanumeric tokens, Lucene stopwords, Porter stemming. IDF is computed over the whole cached split, even when a query is limited to one paper.
- **Dense**: cosine similarity between the query and the cached MiniLM chunk vectors. No reranking, query rewriting, or expansion.
- **Hybrid (weighted)**: `alpha * dense + (1 - alpha) * bm25`, each normalised over its top-`pool` candidates. Scores are exact, so a chunk outside the other retriever's pool is clipped to that pool's minimum rather than guessed.
- **Hybrid (RRF)**: reciprocal rank fusion over the same pools, reported as an ablation and used for rerank candidates.
- **Hybrid + CE rerank** (`--rerank`, `src/rag/retrieval/rerank.py`): the top `n` chunks of weighted fusion and the top `n` of RRF are merged without duplicates and rescored by the cross-encoder, which reads the query and the chunk together. Every other chunk is left out. BM25 top-`n` and dense top-`n` through the same cross-encoder are reported as ablations of the candidate source.

### Setup and metrics

- **Ranking unit.** Chunks are collapsed to a unit by their best score: a paragraph for QASPER, an abstract for SciFact. `k` in the metrics means the number of distinct units.
- **QASPER gold.** Evidence strings are matched to paragraphs (exact match first, then token F1 >= `--tau`). Gold is the union of evidence across answerable annotations. Unanswerable questions, questions without text evidence, and questions whose evidence cannot be matched are excluded and counted in the results JSON. Figure and table evidence is dropped because it is not in the paragraph corpus.
- **Tuning and reporting.** Alpha, and with `--rerank` the candidate count `n`, are chosen on a tune fold by `--select-metric` (nDCG@10) and reported on a disjoint test fold. For QASPER the folds are disjoint sets of papers. For SciFact the tune fold is the train qrels and the test fold is the test qrels. Baselines are reported on the test fold.
- **Metrics.** Recall, Precision, Hit and nDCG at k = 1, 3, 5, 10, plus MRR@10. A paired bootstrap gives 95% intervals for hybrid minus each baseline and, with `--rerank`, for the reranked hybrid minus BM25, dense, and weighted fusion.
- **Precision caveat.** Most QASPER questions have one or two gold paragraphs, so Precision@k is capped at |gold| / k.

### Outputs

Each run writes three files to `results/`, named by dataset and scope (for example `qasper_paper`):

- `results_<tag>.json`: arguments, subset and exclusion counts, evidence match rate, chosen alpha, alpha curves, test and tune metrics, bootstrap intervals, latency. With `--rerank` it also has a `rerank` section (model, chosen `n`, tune-fold curve over `n`, cross-encoder pairs per query) and the rerank latency.
- `table_<tag>.md`: the test-fold metrics table.
- `per_query_<tag>.jsonl`: for every query, the top retrieved units for each method with source document, section, chunk id, score, a gold flag, and the retrieved text. This is the provenance record and the input for error analysis.

### Sanity checks

- On SciFact, BM25 nDCG@10 should land near the published BEIR value of about 0.665.
- In the results JSON, the alpha = 0.0 and alpha = 1.0 rows of the alpha curve should be close to the BM25 and dense rows.
- Check `evidence_match_rate` and the exclusion counts for QASPER. A low match rate means the paper loader is missing some paragraphs.

## End-to-end QA

`scripts/run_qa.py` answers a fixed QASPER subset with each retriever and scores the answers. Run the QASPER `--rerank` evaluation first: alpha and `n` are read from its `results_qasper_paper.json` (or pass `--alpha` and `--rerank-n`).

```bash
python scripts/run_eval.py --dataset qasper --split validation --scope paper --rerank
python scripts/run_qa.py --split validation --num-questions 200

# Final report: 200 QASPER test questions, with the settings fixed on validation
python scripts/run_qa.py --split test --tune-frac 0 --num-questions 200 --alpha 0.7 --rerank-n 20 --tag test
```

- **Subset.** 200 questions are drawn at random (fixed seed) from the papers in the retrieval test fold, so they were not used to choose alpha or n. Questions answered only by a figure or table are skipped; unanswerable questions are kept.
- **Generation** (`src/rag/generation.py`). Each method's top-`k` paragraphs (default `generation.context_chunks` = 5) go to the same model, prompt and temperature. Passages are labelled `[P1]`...`[P5]`; the model replies with an `Answer:` line and a `Citations:` line, and the labels are mapped back to chunk ids.
- **Metrics** (`src/rag/eval/qa_metrics.py`). The official QASPER Answer-F1, overall and by answer type; yes/no exact match; accuracy of the unanswerable decision; how often the context and the citations include a gold paragraph; and a paired bootstrap of Answer-F1 between methods.

Each run writes three files to `results/` (tag `qasper`, plus `_<--tag>` if given):

- `qa_results_<tag>.json`: arguments, alpha and `n` used, subset counts by answer type, per-method metrics, latency, and the bootstrap intervals.
- `qa_table_<tag>.md`: the per-method table (Answer-F1 overall and by type, yes/no EM, unanswerable accuracy, gold in context, gold cited, generation time), a note on the per-type counts, and the bootstrap intervals.
- `qa_per_question_<tag>.jsonl`: for every question, the references and gold paragraphs, and for each method its scores, raw reply, parsed answer, cited chunks with paper, section and text, and retrieved chunk ids.

## Tests

```bash
uv run pytest tests -q
uv run pytest tests/test_rag_end_to_end.py -s
```

The first command runs all tests. The second retrieves SciFact passages and asks Ollama to answer from them, so Ollama has to be running.

## Layout

```
experiments/
  run_final.sh         reruns every experiment in the final report
  final_results/       result files behind Tables 1 to 4
scripts/
  download_data.py     fetch QASPER and SciFact
  build_cache.py       chunk papers, embed, save cache
  run_eval.py          baseline, hybrid and reranked retrieval evaluation
  run_qa.py            end-to-end QASPER QA with citations
  report_tables.py     Tables 1 to 4 as LaTeX, from the result files
src/rag/
  chunking.py, embeddings.py, cache.py, config.py, llm.py
  generation.py        cited-answer prompt and reply parsing
  data/
    papers.py          document loader for both benchmarks
    qasper.py          QASPER papers, questions, answers and evidence
    scifact.py         SciFact abstracts and test queries
  retrieval/
    pipeline.py        dense retrieval + LLM answer
    corpus.py          shared chunked corpus and ranking units
    bm25.py            BM25 from scratch
    retrievers.py      BM25, dense, hybrid, fusion
    rerank.py          cross-encoder reranking of fused candidates
  eval/
    metrics.py         ranking metrics and bootstrap
    tasks.py           QASPER and SciFact query/gold builders
    qa_metrics.py      QASPER Answer-F1, yes/no and unanswerable scoring
```

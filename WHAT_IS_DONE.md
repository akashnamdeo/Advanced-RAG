# Advanced-RAG — what's done

Corpus: 100 arXiv PDFs → 9,577 chunks (1,200 chars) → `text-embedding-3-small` vectors (1536-d), already in `data/`.
Models: `gpt-4o-mini` (chat, judge) and `text-embedding-3-small`, both set in `.env` (`CHAT_MODEL`, `EMBEDDING_MODEL`).

---

## Step 1 — Vector DB code

| File | What it does |
|---|---|
| `params.yaml` | All settings (models, collection, `k`, compression, eval config). |
| `src/config/` | Loads `params.yaml`, validates it strictly with Pydantic. `.env` model names override it. |
| `src/app/clients.py` | Shared params, logger, and the chat LLM (created lazily). |
| `src/app/vector_store.py` | Chroma store + retriever (top-`k` + contextual compression) + `upsert_documents()`. |
| `src/experiment/rebuild_vector_store.py` | Entry point: wipes `Embedding/` and rebuilds (or `--sync` for changed chunks only). |

**Pre-computed vectors:** the chunks are already embedded, so it **loads the existing vectors** from `data/embeddings/*.jsonl` —
no embedding API calls, no cost. The OpenAI embedder is only used at query time to embed the question.

`upsert_documents()`:
1. Reads `data/metadata.jsonl` → real arXiv title + URL per PDF.
2. Reads every `data/embeddings/*.jsonl` (one chunk per line: id, text, payload, vector).
3. Gives each chunk the id `<pdf>::<index>` and a `chunk_hash` (SHA-256 of text).
4. Skips chunks whose hash is unchanged (re-sync is a no-op).
5. Checks every vector is 1536-d, then upserts in batches of 1,000 with metadata
   (source, page, title, url, chunk_uuid, chunk_hash).

## Step 2 — Embeddings stored in `Embedding/`

- Chroma persisted to `Embedding/` (~156 MB), 9,577 chunks, collection `advanced_rag`.
- Verified: re-sync upserted 0 chunks; querying with a stored vector returns that chunk at distance 0 with correct title/URL/page.
- `Embedding/` is git-ignored (SQLite file > GitHub's 100 MB limit) — rebuild with:

```
uv sync
uv run python src/experiment/rebuild_vector_store.py
```

## Step 3 — Golden dataset (`src/Golden/generate_goldens.py`)

Uses DeepEval's `generate_goldens_from_contexts` (not `generate_goldens_from_docs`), because the text
is already chunked: `from_docs` would re-load the PDFs, re-chunk and re-embed them with its own settings.

### How one golden is made

1. **Load** all chunks + vectors from `data/embeddings/`. Drop junk chunks: < 400 chars, references,
   equations / non-English text (> 2% non-ASCII), flowcharts / code dumps (repetitive words, many `name(`).
2. **Pick a random PDF** (PDFs are shuffled once with `--seed`, so no PDF repeats until all are used)
   and **a random chunk** from it → the **seed**.
3. **Find its `--neighbours` nearest chunks** in the same PDF (cosine similarity on the stored vectors).
4. **Context** = text of seed + neighbours (3 chunks when `--neighbours 2`). DeepEval only sees text, never vectors.
5. **DeepEval** (gpt-4o-mini), per context: writes `--per-context` question(s) → critic scores it
   (rewritten up to `--retries` times if below `--quality`) → evolved once to make it harder →
   expected answer written from the same chunks.

**Total questions = `--contexts` × `--per-context`.** `k: 3` in `params.yaml` is unrelated (retriever top-k at query time).

### Example (5 questions)

`--contexts 5 --per-context 1 --neighbours 2`

```
PDF A → seed chunk → + 2 nearest chunks from PDF A → context 1 → 1 question
PDF B → seed chunk → + 2 nearest chunks from PDF B → context 2 → 1 question
... (C, D, E)                                                    = 5 questions
```

One golden (illustrative — context from `2611.09342v1.pdf`, Syn2DRE, page 4):

```json
{
  "question": "In Syn2DRE, how are reliable pseudo-labels selected, and why are different percentages used for positive and negative entity pairs?",
  "expected_answer": "Pairs are ranked by increasing uncertainty; the top 30% of positive pairs and top 10% of negative pairs are kept, because about 97% of entity pairs are negative (class imbalance).",
  "quality": 0.8,
  "type": "single_doc",
  "source_files": "2611.09342v1.pdf",
  "pages": [4, 4, 4],
  "context": ["<seed chunk>", "<neighbour 1>", "<neighbour 2>"]
}
```

`pages` = the PDF page of each of the 3 chunks (seed first).

### Command

```
uv run python src/Golden/generate_goldens.py --contexts 10 --per-context 1 --neighbours 2
```

Add `--dry-run` to only build/inspect contexts (no API calls). Output in `src/Golden/output/`:
`goldens.json`, `goldens_review.csv`, `contexts_preview.json`, `failed_contexts.json` (if any failed).

### Problems hit and fixed

| Problem | Cause | Fix |
|---|---|---|
| `can't open file` | ran from parent folder `AdvanceRAG` | run from `Advanced-RAG` |
| Wrong data path | `ROOT` was one level too shallow | `parent.parent.parent` |
| `TimeoutError` (88.5 s) / `LengthFinishReasonError` (16k tokens) | gpt-4o-mini in strict JSON-schema mode sometimes never closes the JSON and pads to the token limit | `PlainJSONOpenAIModel`: DeepEval makes normal calls and parses JSON itself |
| Looping on messy chunks | flowchart / equation text | stricter junk filter |
| One failure lost the whole run | all contexts in one batch | one context at a time, `try/except`, saved after each, re-run resumes |
| Runaway cost per failure | no cap | `--max-tokens 2000` per reply, temperature 0.3 |

---

## Step 4 — Evaluation: 7 metrics (`src/evals/`)

| # | Metric | Checks | Needs |
|---|---|---|---|
| 1 | Contextual Recall | retrieval found everything needed for the expected answer | input, expected, retrieval_context |
| 2 | Contextual Precision | relevant chunks ranked above irrelevant ones | input, expected, retrieval_context |
| 3 | Contextual Relevancy | share of retrieved text that is relevant | input, retrieval_context |
| 4 | Faithfulness | answer supported by retrieved chunks (no hallucination) | input, actual, retrieval_context |
| 5 | Answer Relevancy | answer addresses the question | input, actual |
| 6 | answer correctness (GEval) | answer matches the expected answer | input, expected, actual, retrieval_context |
| 7 | simple explanation (GEval) | answer is easy to follow | input, actual |

| File | Purpose |
|---|---|
| `metrics.py` | The 7 metrics defined once (GEval criteria written for readers of research papers). |
| `judge.py` | gpt-4o-mini judge in plain-JSON mode (same looping fix as the goldens script). |
| `individual_evals/*.py` | One script per metric on a sample test case; `run_all_samples.py` runs all 7 samples. |
| `src/app/rag_workflow.py` | RAG flow: retrieve → prompt → gpt-4o-mini (LangGraph, traced in Langfuse). |
| `generate_eval_dataset.py` | Runs the RAG on every golden → `data/evaluation/eval_dataset/evaluation_dataset_final.json`. |
| `evaluate_rag_app.py` | Runs all 7 metrics on that dataset → `reports/` + `reports/metrics_summary.json`. |

### Commands (in order)

```
uv run python src/evals/individual_evals/run_all_samples.py   # sanity check, ~20 calls
uv run python src/evals/generate_eval_dataset.py              # RAG answers for the goldens
uv run python src/evals/evaluate_rag_app.py                   # all 7 metrics together
```

`--limit N` on the last two for a cheap trial. Cost on gpt-4o-mini ≈ $0.01 per question.

---

## Step 5 — Langfuse: system prompt + tracing

The system prompt is no longer in code. It lives in Langfuse as `rag_app_system_prompt`
(name + label in `params.yaml`: `prompt_name`, `prompt_label: production`). Keys in `.env`:
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`.

| File | Purpose |
|---|---|
| `src/app/system_prompt_versioning.py` | Creates a new prompt version (text in `SYSTEM_PROMPT`, RAG settings saved in its config). |
| `src/app/load_system_prompt.py` | Prints a version by label or number. |
| `src/app/update_system_prompt.py` | Moves a label to a version (e.g. promote v3 to `production`). |
| `src/app/rag_workflow.py` | Fetches the prompt by label; each `answer()` is one Langfuse trace (root span + retrieval, compression and generation spans), with the generation linked to the prompt version. |

`generate_eval_dataset.py` traces every question (tag `eval-dataset`), saves the `prompt_version` used, and flushes at the end.

```
uv run python src/app/system_prompt_versioning.py --label production   # once: create v1 used by the app
uv run python src/app/load_system_prompt.py                            # check it
uv run python src/evals/generate_eval_dataset.py --fresh               # answers + traces
uv run python src/evals/evaluate_rag_app.py
```

Changing the prompt: edit `SYSTEM_PROMPT` → `system_prompt_versioning.py` (label `staging`) → evaluate →
`update_system_prompt.py --version N --label production`.

---

## Step 6 — Experiment tracking: local MLflow

| File | Purpose |
|---|---|
| `src/experiment/execute_experiment_pipeline.py` | One experiment end to end: logs params (+ Langfuse prompt version), regenerates the eval dataset fresh, runs the 7 metrics, logs metrics + artifacts, tags the run `stage=challenger`. |
| `utils/mlflow_utils.py` | Local MLflow setup (`mlflow.db` + `mlartifacts/`), run history (`historical_runs.json`), champion/challenger tag helpers + a small CLI. |

```
uv run python src/experiment/execute_experiment_pipeline.py --limit 2   # cheap trial
uv run python src/experiment/execute_experiment_pipeline.py             # all goldens
uv run python utils/mlflow_utils.py                                     # show champion / challenger
uv run python utils/mlflow_utils.py --set-champion <run_id>             # first time only
uv run python utils/mlflow_utils.py --promote | --reject
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db                # http://127.0.0.1:5000
```

---

## Step 7 — Vector DB rebuilt automatically when chunk params change

`params.yaml` → `rag_app`: `chunk_size` (chars), `chunk_overlap` (chars), `embedding_model`, `embedding_dimensions`
= the **build config**. Each build config has its own Chroma collection in `Embedding/`:
`advanced_rag_cs<size>_ov<overlap>_<model>_d<dims>` (e.g. `advanced_rag_cs1200_ov200_3small_d1536`).

| Where | What |
|---|---|
| `src/app/vector_store.py` → `ensure_vector_store()` | Reuses the collection if this config is already built; otherwise builds it. 1200/200 + 3-small = load pre-computed vectors (free); anything else = `build_from_pdfs()`: `data/pdfs` → per-page chunks → OpenAI embeddings → upsert (resumable). |
| `src/experiment/execute_experiment_pipeline.py` → `run_experiment()` | **Step 1** calls `ensure_vector_store()` before anything else; logs tags `vector_collection`, `vector_store_action` and metric `vector_store_chunks`. |
| `src/experiment/rebuild_vector_store.py` | Manual: build/reuse, `--force` rebuild, `--list` collections. |

Goldens are not regenerated: every config answers the same fixed questions.
A full PDF rebuild ≈ 2.7M embedding tokens ≈ $0.05 with text-embedding-3-small, a few minutes.

---

## params.yaml — what each section drives

| Section | Used by |
|---|---|
| `rag_app` | `app/clients.py`, `app/vector_store.py`, `app/rag_workflow.py`. Chunking: `chunk_unit` (`chars` or `tokens` with `tokenizer_encoding`), `chunk_size`, `chunk_overlap`; changing these or the embedding model gives a new collection, built on the next pipeline run. |
| `golden_dataset` | `src/Golden/generate_goldens.py` defaults (models, `max_goldens_per_context`, output file, `filtration_config`, `evolution_config`). `context_construction_config` = our own context builder (`num_contexts`, `neighbours`, `cross_ratio`, `seed`), replacing DeepEval's document-chunking one. CLI flags override. |
| `evaluation_dataset` | `src/evals/generate_eval_dataset.py` output file name. |
| `evaluation` | `src/evals/evaluate_rag_app.py` + judge (`judge_llm`, `judge_max_tokens`, concurrency, report folders). |

`CHAT_MODEL` in `.env` overrides every chat model (RAG, compression, goldens generator + critic, judge);
`EMBEDDING_MODEL` overrides `embedding_model`. All sections are logged as MLflow params on each experiment.

---

## Step 8 — Guardrails + two LangGraph flows

| File | Purpose |
|---|---|
| `src/app/guardrails.py` | 6 validators in 3 layers (Guardrails AI, all LLM-based on gpt-4o-mini): input `LLMJailbreak` / `OnTopic` / `LLMPII` → `check_input()`; retrieval `PromptInjectionDetector` → `check_retrieval()` (off unless `retrieval_guard: true`); output `ReadingTime` (warning) / `LenientRelevancyEvaluator` → `check_output()`. Settings in `params.yaml` → `guardrails`. |
| `src/app/rag_workflow.py` | LangGraph flow **without** guardrails: retrieve → augmentation → generation. Used by evaluation + experiment pipeline. |
| `src/app/rag_workflow_with_guardrails.py` | LangGraph flow **with** guardrails: input_guardrail → retrieve → retrieval_guardrail → augmentation → generation → output_guardrail, with `blocked_fallback` / `soft_fallback`. For serving users. |

```
uv run python -m app.guardrails                         # test each guardrail on samples
uv run python -m app.rag_workflow "question"            # answer, no guardrails
uv run python -m app.rag_workflow_with_guardrails       # demo questions through the guarded flow
```
Guardrails AI telemetry off: `C:\Users\<you>\.guardrailsrc` containing `enable_metrics=false`.

---

## Not done yet

Guardrails, automatic regression/promotion gates (`thresholds.json`, `test_regression.py`, `test_promotion.py`), CI/CD, Docker, deployment.

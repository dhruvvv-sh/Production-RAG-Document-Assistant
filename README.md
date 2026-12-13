# Production RAG Document Assistant

A production-oriented PDF question-answering service built incrementally with
FastAPI, PostgreSQL, BM25, sentence-transformer embeddings, and cross-encoder
reranking.

## Delivery roadmap

1. **Foundation and PDF ingestion (implemented)** — service configuration,
   PostgreSQL persistence, PDF validation/extraction, page-aware 500–800 token
   chunking, upload/status APIs, migrations, and tests.
2. **Hybrid retrieval (implemented)** — BM25 and sentence-transformer indexes,
   pgvector cosine search, score normalization/fusion, retrieval API, and
   Recall@k evaluation.
3. **Cross-encoder reranking (implemented)** — retrieve 20 candidates, rerank
   query-passage pairs, return the best five, and measure MRR, evidence precision,
   and latency.
4. **Grounded answer generation (implemented)** — configurable model provider,
   structured claim generation, page-level citations, support validation, and
   safe insufficient-evidence responses.
5. **Evaluation and production hardening (in progress)** — Langfuse tracing,
   Prometheus metrics, Ragas evaluation and regression gating are implemented.
   Background jobs, caching and deployment remain future work.

Stages 1 through 4 and the observability and evaluation portion of stage 5 are included.

## Stage 1 architecture

The upload endpoint validates a PDF, extracts text page by page, chunks it with
the `cl100k_base` tokenizer, and stores the document and chunks transactionally.
Chunk boundaries prefer paragraph and sentence endings while enforcing a hard
maximum of 800 tokens. Page numbers are retained for later citations.

## Stage 2 architecture

Ingestion embeds every chunk with `sentence-transformers/all-MiniLM-L6-v2` and
stores its normalized 384-dimensional vector in PostgreSQL. Dense retrieval uses
pgvector cosine distance and an HNSW index. Keyword retrieval builds a BM25 index
over the requested document scope. The service independently min-max normalizes
both result sets and combines them with a configurable dense weight.

Chunks longer than MiniLM's input limit are embedded in overlapping model-token
windows and mean-pooled, preventing silent truncation of 500–800 token chunks.

Every result includes its document, filename, PDF page, chunk text, dense score,
BM25 score, and combined score. These identifiers and page numbers form the
evidence references used by the citation stage.

## Stage 3 architecture

Hybrid retrieval supplies 20 candidates to
`cross-encoder/ms-marco-MiniLM-L-6-v2`. The cross-encoder scores each
query-passage pair and the API returns the five highest-scoring evidence chunks.
Long passages are evaluated in overlapping windows and use their best window
score. The response includes original retrieval rank, reranker score, final rank,
candidate count, and retrieval/reranking/total latency.

## Stage 4 architecture

The query endpoint retrieves and reranks evidence before sending an allow-listed
set of evidence IDs and text to the configured language model. The model returns
structured atomic claims rather than final citation markup. The server then:

1. Rejects evidence IDs that were not retrieved.
2. Scores every claim-citation pair with the configurable NLI entailment model.
3. Removes citations and claims below the configured support threshold.
4. Constructs the final answer and numbered page-level citations itself.
5. Returns a safe insufficient-evidence response when no supported claims remain.

The default provider uses the OpenAI Responses API with structured output and
`store=false`. Set `OPENAI_API_KEY` in `.env`; `LLM_PROVIDER`, `LLM_MODEL`, and
`FAITHFULNESS_MODEL`, and `CLAIM_SUPPORT_THRESHOLD` are configurable. Provider
failures return `503` without exposing a fabricated answer.

## Quick start

Requirements: Docker (recommended), or Python 3.11–3.13 and an existing
PostgreSQL instance.

```bash
cp .env.example .env
docker compose up --build
```

The API is then available at `http://localhost:8000`; interactive docs are at
`http://localhost:8000/docs`.

```bash
curl http://localhost:8000/health/live
curl -F "file=@document.pdf" http://localhost:8000/api/v1/documents
curl http://localhost:8000/api/v1/documents/<document-id>
curl -X POST http://localhost:8000/api/v1/retrieval/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"What is the annual leave allowance?","candidate_k":20,"top_k":5}'
curl -X POST http://localhost:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the annual leave allowance?"}'
```

The upload limit defaults to 25 MiB. Duplicate content returns the existing
document rather than storing it twice.

## Local development

```bash
uv sync --extra dev
cp .env.example .env
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
uv run pytest
```

Tests use in-memory SQLite and do not require a running PostgreSQL server.

## Retrieval evaluation

Run the bundled labeled corpus against the configured embedding model:

```bash
uv run rag-evaluate
uv run rag-evaluate --dataset path/to/labeled-dataset.json --k 5
```

The bundled 24-chunk smoke dataset currently scores `1.00` dense Recall@5,
`1.00` hybrid Recall@5, `0.875` hybrid MRR, and `1.00` reranked MRR. Precision@5
is `0.20` before and after reranking because each smoke query has exactly one
labeled relevant chunk, making `0.20` its maximum. The target production metrics
must be measured on a larger dataset with complete relevance judgments; the
evaluator calculates the scores and latency without hard-coding outcomes.

Grounded responses include citation correctness, faithfulness, confidence,
unsupported claims, all retrieved evidence, and stage-by-stage latency. The
evaluation module aggregates citation correctness and answer faithfulness across
a result set. The 92% citation-correctness and 87% faithfulness targets remain
targets until measured with representative labeled questions and an enabled LLM
provider.

## Observability

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` to
enable Langfuse tracing. Each `/api/v1/query` request records a root trace and
retrieval, reranking, generation, and validation observations. The generation
records its prompt context, structured output, model, and OpenAI token usage.
The response includes `trace_id`, `input_tokens`, and `output_tokens`. Langfuse
infers per-request cost when it has pricing for the configured model; otherwise
configure model pricing in Langfuse. Tracing is disabled when keys are absent.

`GET /metrics` exposes Prometheus counters for HTTP status and LLM token usage,
plus HTTP latency histograms. Query errors are counted by stage. Build p50/p95
latency, failure-rate, token and cost dashboards from these metrics and Langfuse.
The project continues to use PostgreSQL because pgvector is required for dense
retrieval; adding MySQL would create a second data store without serving that
pipeline.

## Answer evaluation and CI gate

Install the evaluation dependencies with `uv sync --extra dev --extra eval`.
Prepare a JSON benchmark with **at least 100 independently reviewed questions**
against documents already ingested into the API:

```json
{
  "questions": [
    {
      "question": "How much annual leave does a full-time employee receive?",
      "document_ids": ["ingested-document-id"],
      "relevant_chunk_ids": ["ingested-chunk-id"]
    }
  ]
}
```

`document_ids` is optional; `relevant_chunk_ids` contains the actual ingested
chunk IDs that answer the question. Use a stable ingestion snapshot so labels
remain valid. Store an **approved measured** baseline such as
`{"faithfulness": 0.88, "retrieval_recall": 0.84}` in a JSON file. These values
are an example format, not a claim about this project. Then run:

```bash
export OPENAI_API_KEY=...
uv run rag-evaluate-answers --dataset benchmark.json --baseline baseline.json \
  --base-url http://localhost:8000 --report answer-evaluation-report.json
```

The runner calls the live query API and scores answer faithfulness and answer
relevance with Ragas. It computes retrieval recall from labeled chunk IDs,
reports p50/p95 latency and token totals, and fails if faithfulness or retrieval
recall drops **more than 5% relative** to the baseline. A missing benchmark,
fewer than 100 questions, missing API key, or evaluation error also fails.
The `Quality` GitHub Actions workflow runs tests on pushes and pull requests;
its manual `answer-regression` job runs the live gate with the benchmark path,
baseline path, API URL, and `OPENAI_API_KEY` secret. Require that job before a
deployment when the benchmark and API are available. No 100-question benchmark
or measured baseline is included yet, so no benchmark score is asserted here.

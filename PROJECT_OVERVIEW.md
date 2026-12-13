# Project overview

This guide describes the **current working tree**, including uncommitted changes. Source references are relative to the repository root. See [ARCHITECTURE.md](ARCHITECTURE.md), [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md), [EVALUATION_AND_METRICS.md](EVALUATION_AND_METRICS.md), [RAG_FUNDAMENTALS.md](RAG_FUNDAMENTALS.md), [INTERVIEW_PREPARATION.md](INTERVIEW_PREPARATION.md), and [IMPROVEMENTS.md](IMPROVEMENTS.md). Five editable diagrams are in [architecture/](architecture/).

## Problem and solution

The service answers questions about uploaded text-based PDFs while returning document/page/chunk evidence. It extracts and stores page-aware text and vectors once, retrieves relevant passages per question, and generates claims constrained by those passages. This helps with documents too large or numerous to fit economically in one prompt, and lets users inspect sources. Sending a whole document can be simpler and may be preferable for small documents or questions requiring global context; retrieval introduces its own miss and ranking errors. See `upload_document`, `_answer_question` in [routes.py](src/app/api/routes.py).

There is **no custom frontend** in the repository. A client uses HTTP or FastAPI's generated `/docs`. The backend is FastAPI/Pydantic, SQLAlchemy/PostgreSQL with pgvector, pypdf, tiktoken, sentence-transformers, and OpenAI. Docker Compose runs the API and PostgreSQL. `pyproject.toml` is the dependency manifest.

## End-to-end

1. `POST /api/v1/documents` checks MIME type or filename, size and emptiness. `ingest_pdf` hashes bytes, deduplicates, extracts text by page, chunks each page, embeds chunks, and commits a ready document and its chunks together. The original PDF bytes are not stored.
2. `POST /api/v1/query` optionally filters document IDs, embeds the question, gets pgvector cosine and in-memory BM25 candidates, normalizes and fuses scores, then cross-encoder reranks the shortlist.
3. The top passages become evidence `E1`, `E2`, etc. OpenAI returns structured claims and evidence IDs. The server checks the IDs and NLI entailment, discards unsupported claims/citations, builds numbered references, and returns evidence, scores and timing. It abstains when no evidence or supported claim remains.

Relevant code: [ingestion.py](src/app/services/ingestion.py), [retrieval.py](src/app/services/retrieval.py), [reranking.py](src/app/services/reranking.py), [answering.py](src/app/services/answering.py).

This goes beyond a thin LLM call through page-aware storage, two retrieval methods, reranking, citations and support checking, two evaluation tools, migrations, health checks, metrics and optional tracing. It is **production-oriented**, not proof of production readiness: no authentication/tenant isolation, background ingestion, OCR, operational benchmark or deployment infrastructure is present. Main engineering challenges include extraction quality, tokenization boundaries, recall versus latency, trustworthy citations, evaluation labels and scaling. Status values `processing` and `failed` exist in the schema, but the current ingestion path writes `ready` only after processing completes.

## Repository analysis and reading order

The repository contains one Python service under `src/app`, SQL migrations, seven test modules, deployment configuration and a small labeled retrieval dataset. The tests replace the real embedder, reranker, LLM and validator with fakes and use SQLite; they are useful functional tests, not a pgvector or model quality benchmark. CI runs lint/tests, with a separate manually dispatched live answer regression job. The included smoke corpus and README do **not** establish the supplied performance claims. The detailed audit explains the gap.

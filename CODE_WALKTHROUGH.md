# Code walkthrough

Example: `policy.pdf` has text on page 12: “Employees receive 20 days of annual leave.” The question is “How many days of leave?” Exact retrieval/reranking and model outputs depend on the models and document; the IDs and claim below are illustrative.

## 1. Upload and validation

`api/routes.py:upload_document` receives multipart `file`; dependencies supply `Session`, `Settings`, `Embedder`. It accepts MIME `application/pdf` **or** `.pdf` filename, reads at most `max_upload_size_bytes+1`, rejects empty (400), oversize (413), unsupported type (415); PDF parse errors become 422. Default limit is 25 MiB. The route creates `TokenChunker` and calls `ingest_pdf`. Valid MIME/extension is not a content security guarantee. CPU-heavy work in this async endpoint is synchronous.

## 2. Parse, chunk, embed and commit

`services/ingestion.py:ingest_pdf` takes bytes, filename, content type, chunker and embedder. It computes `digest=sha256(content).hexdigest()` and returns an existing document and `False` on duplicate (HTTP 200). Otherwise `pdf.extract_pages` uses `PdfReader(BytesIO(content))`; pypdf extraction gives `PdfPage(number,text)` and rejects encryption and totally textless PDFs. Tables can be flattened/misordered; scanned pages lack OCR. `TokenChunker.chunk_pages` returns page-local `TextChunk`s; `_chunk_page` chooses token-limited, overlapping boundary-aligned slices. A completely empty page yields none. `SentenceTransformerEmbedder.embed_documents` tokenizes, windows, embeds, mean pools and normalizes; it verifies configured 384 dimensions. `ingest_pdf` checks vector count, creates `Document(status=READY)` and `Chunk` records, calls `db.add`, `commit`, `refresh`. Returns metadata and count; bytes themselves are not saved. Errors before commit do not produce a persisted FAILED record; duplicate races can raise database uniqueness errors.

```python
# src/app/services/ingestion.py
pages = extract_pages(content)
text_chunks = chunker.chunk_pages(pages)
embeddings = embedder.embed_documents([chunk.content for chunk in text_chunks])
```

## 3–6. Question, embedding, dense and BM25 fusion

`api/routes.py:answer_question` wraps `_answer_question` in an optional trace. `QueryRequest` includes question, optional `document_ids`, `top_k` (default 5), `candidate_k` (default 20) and `dense_weight` (default .55). `retrieval.hybrid_search` reads all scoped ready chunks via `_base_statement`, creates `query_vector=embedder.embed_query(query)`, then `_dense_scores` issues PostgreSQL pgvector cosine search limited to `max(retrieval_candidate_limit, candidate_k)` (default 50). SQLite instead calculates Python cosine. `BM25Index` tokenizes all scoped texts and scans the corpus for lexical matches; `keyword_hits` is truncated at that same limit. Each list is independently normalized, IDs unioned, absent scores filled with zero, and `top_k=candidate_k` hybrid hits returned. For example, relevant chunk `C12` may appear in either or both lists. Failures include embedding model loading/incompatible dimensions, database errors, term mismatch, candidate cutoff, cold start and expensive corpus-wide scan.

```python
# src/app/services/retrieval.py
candidate_ids = set(dense_scores) | set(bm25_scores)
# Each candidate is ordered by the weighted sum of its normalized scores.
```

## 7. Rerank

`reranking.rerank_hits(question,candidates,reranker,top_k=request.top_k)` invokes `CrossEncoderReranker.score`; long passage windows are scored and the maximum retained. Results preserve `retrieval_rank` and include `rerank_score`; `final_rank` is assigned in `_answer_question`. `candidate_k=max(request.top_k, requested_or_default)`; a missing relevant candidate cannot be recovered. Model inference latency and unexpected score count are failure points.

## 8–9. Construct evidence and generate

`answering.evidence_prompt_items` assigns `E1` etc. to reranked passages and supplies filename, 1-based PDF page and full chunk content. If no reranked hits, `_answer_question` returns insufficient evidence with zero generation/validation time. Otherwise `OpenAIResponsesProvider.generate_with_usage` sends the question and evidence as JSON, a system instruction and `GeneratedAnswer` schema to `client.responses.parse`, default model `gpt-4o-mini`, `store=False`; returns parsed `claims`, `insufficient_evidence`, and token usage. No prompt-level token budget is enforced. Missing key/provider or API/parsing failure raises `LLMProviderError` and route responds 503. Prompt instruction to ignore document instructions reduces but cannot guarantee protection from injection.

```python
# src/app/services/llm.py (abbreviated)
response = self.client.responses.parse(
    model=self.model, input=[...], text_format=GeneratedAnswer, store=False
)
```

## 10. Validate and return

`answering.validate_and_build_answer` maps E IDs back to the exact `RerankedHit`. It deduplicates per-claim IDs, counts missing/unknown references as invalid, and passes valid passage/claim pairs to `NLISupportValidator.score` (passage premise, claim hypothesis, softmax entailment; maximum over passage windows). IDs with score ≥ `claim_support_threshold` (.5 default) survive. Unsupported claims are removed, retained text gets numbered markers, and `AnswerCitation` exposes document ID, filename, page and chunk. Example: “Employees receive 20 days of annual leave [1].” The response also exposes all reranked evidence, unsupported claims, automatic scores, confidence, stage timings, optional trace ID and token usage. If the model marks insufficient evidence or no claim survives, the fixed abstention message is returned. NLI failure, model truncation, ambiguous references, false acceptance/rejection and misleading extraction are material risks. Trace content may leave the service when Langfuse is configured.

## API and operational checks

`GET /api/v1/documents/{id}` returns metadata or 404. `POST /api/v1/retrieval/search` exposes raw retrieval diagnostics and optional rerank bypass; `/health/live`, `/health/ready`, `/metrics` provide health/telemetry. `tests/conftest.py` injects fake models and SQLite; `tests/test_api.py`, `test_chunking.py`, `test_bm25.py`, `test_reranking.py`, `test_answering.py`, `test_evaluation.py`, `test_observability.py` test basic behavior, not real model accuracy, concurrent ingestion, real PDFs, Postgres/HNSW, adversarial inputs or production scale.

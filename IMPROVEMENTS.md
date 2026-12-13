# Ranked improvements

Ratings are relative estimates (high/medium/low), not measured outcomes. Order favors the strongest combination of engineering and interview value.

| Rank | Improvement | Engineering value | Difficulty | Resume impact | Interview value |
|---|---|---|---|---|---|
| 1 | Build a representative, versioned benchmark with human relevance and claim/citation labels; compare live dense, hybrid and reranked paths on the same held-out data, report uncertainty, coverage and abstention. | High | High | High | High |
| 2 | Add authentication and per-user/tenant document authorization to upload, search, query and telemetry, including tests for cross-tenant access. Define retention and trace redaction. | High | High | High | High |
| 3 | Replace per-request corpus-wide BM25 rebuild with a persistent indexed lexical search, profile pgvector query plans under document filters, and batch/limit fetched rows. Measure recall, p95, memory and cost before and after. | High | High | High | High |
| 4 | Make ingestion durable and asynchronous: persist processing/failed states, use an idempotent job and retries, handle concurrent hashes, timeouts and cleanup. Maintain transactional publication of ready chunks. | High | High | High | High |
| 5 | Improve source fidelity and context control: detect low-quality extraction, surface per-page failures, evaluate OCR/table extraction where needed; add model-specific prompt token budgeting and page-boundary-aware context. Validate with representative documents. | High | High | Medium | High |

The exact first implementation should follow observed errors. For instance, OCR adds cost and may introduce errors, while persistent lexical indexing increases operational complexity. Evaluation should guide all other changes; neither new infrastructure nor a higher NLI score alone proves better answers.

# Interview preparation

Use these as adaptable explanations, not claims of unmeasured performance. Cite the actual code and be candid about the current maturity.

## 60 seconds

“I built a PDF question-answering API that retrieves page-level evidence before generating an answer. During upload it extracts page text, makes overlapping token-bounded chunks and stores normalized MiniLM embeddings in PostgreSQL with pgvector. At query time it combines dense cosine retrieval with BM25 keyword matching, reranks candidates using a cross-encoder, and gives the top passages to an LLM as numbered evidence. The model outputs structured claims; the server checks evidence IDs and NLI support before constructing page citations or abstaining. I added retrieval evaluation, an optional Ragas-based live evaluation, health checks, metrics and tracing. The biggest next steps are a representative human-labeled benchmark, tenant isolation and scaling ingestion and lexical search.”

## Three minutes

“The problem is to answer questions over uploaded PDFs with inspectable evidence. The FastAPI upload route validates size and type; pypdf extracts pages and the chunker creates page-local chunks targeting 500–800 cl100k tokens with 80 overlap. Each chunk is embedded using all-MiniLM-L6-v2; long passages are windowed before normalized vectors are averaged. PostgreSQL stores chunks and 384-dimensional pgvector embeddings; a SHA-256 hash deduplicates byte-identical uploads.

A query optionally scopes document IDs. The service embeds it and independently retrieves cosine neighbors and BM25 lexical matches. Each candidate list is min-max normalized and combined at default weights .55 dense and .45 BM25. The default top 20 combined candidates are reranked with a query-passage cross-encoder and the top five are supplied to the LLM. The LLM returns claims referring to evidence IDs. Server-side validation checks membership and an NLI entailment score, removes unsupported claims, then constructs citations containing document, page and chunk IDs. It returns an insufficient-evidence response when nothing usable remains.

The offline evaluator computes retrieval recall, MRR, precision and latency; a separate live runner uses labeled chunk IDs and Ragas. The small bundled smoke set is not a production benchmark, and the advertised target numbers aren't established. Limitations include no OCR, synchronous ingestion, per-query BM25 rebuilding, no explicit prompt budget and no access control. I would establish reliable ground truth and isolation first, then profile scaling and improve extraction.”

## Ten-minute walkthrough

1. **Problem and interface (1 min):** Identify the PDF QA problem and why source references matter. Show `/docs`, upload, search and query; mention no custom UI.
2. **Ingestion (2 min):** Trace `upload_document → ingest_pdf → extract_pages → TokenChunker → SentenceTransformerEmbedder` and transactional persistence. Explain SHA deduplication, page numbers, per-page boundaries and long model-token windows. Explain scanned PDF/table limitations and that processing/failed statuses are not persisted by this path.
3. **Storage (1 min):** Describe document/chunk schema, 384-dimensional vector and HNSW cosine index. The PDF bytes are not stored; `document_ids` are filters, not authorization.
4. **Retrieval (2 min):** Explain dense paraphrase vs exact keyword retrieval; list top 50 per method by default, min-max per list, union, weighted fusion and top 20. Discuss equal-score normalization, candidate truncation and per-request BM25 rebuild. Clarify that index use is planner-dependent.
5. **Reranking and generation (2 min):** Cross-encoder scores query–passage windows; max over windows, top five. Show evidence IDs and structured claims, server-side membership and NLI validation, server-generated citations, and abstention. Discuss weaknesses in NLI, extraction and prompt-injection handling.
6. **Evaluation/operations (1 min):** Recall, MRR and precision measure different aspects. Separate offline smoke evaluation from live Ragas evaluation; no included representative 100-question benchmark. Mention stage timings, Prometheus, optional Langfuse, manual CI regression gate, and risks of tracing sensitive text.
7. **Trade-offs (1 min):** Prioritize labeled benchmark, tenant isolation, retrieval profiling and asynchronous ingestion. Be explicit that accuracy, latency and scale are not demonstrated by the checked-in smoke data.

## Forty interview questions

Each answer references the implementation or states a general concept. “Follow-up” and “Avoid” are examples to practice, not exhaustive lists.

### Basic RAG concepts

1. **What is RAG?** Answer: Retrieve external evidence for a question, then condition generation on it; this code retrieves chunks before calling the model (`routes._answer_question`). Why: tests architecture basics. Follow-up: When would full-context prompting win? Avoid: claiming retrieval guarantees truth.
2. **Why not send the whole PDF?** Answer: Large or multiple documents can exceed context and raise cost; retrieval selects evidence, at the risk of misses. Why: tests trade-offs. Follow-up: What about small PDFs? Avoid: claiming full-context never works.
3. **What is a chunk?** Answer: A page-local token-bounded text slice with a page number (`chunking.TokenChunker`). Why: connects preprocessing and retrieval. Follow-up: What happens at page boundaries? Avoid: assuming each chunk is 800 tokens.
4. **Why overlap?** Answer: It preserves some local context across chunk boundaries; default is 80 tokens within a page. It costs storage and can duplicate evidence. Why: tests retrieval design. Follow-up: How would you tune it? Avoid: claiming overlap spans pages.
5. **Why 500–800 tokens?** Answer: A configurable context-versus-specificity compromise, not a universal optimum; short pages and last chunks can be shorter (`config.Settings`). Why: checks critical thinking. Follow-up: How would you test alternatives? Avoid: claiming that this range was proven optimal.
6. **What happens to a scanned PDF?** Answer: `pdf.extract_pages` uses pypdf text extraction and has no OCR; if no page has text, it rejects the PDF. Why: probes real ingestion. Follow-up: What if only some pages are scanned? Avoid: saying all scanned pages always fail.
7. **How are citations made?** Answer: The LLM proposes evidence IDs; `validate_and_build_answer` checks them and constructs numbered citations with page and chunk metadata. Why: probes provenance. Follow-up: Can the NLI model be wrong? Avoid: claiming citations are human-verified.

### Intermediate retrieval and embeddings

8. **What is an embedding?** Answer: A vector encoding text for similarity; this service uses a 384-dimensional sentence-transformer. Why: tests the semantic retrieval foundation. Follow-up: How does vector dimension affect storage? Avoid: calling a vector a factual index.
9. **What does cosine similarity mean?** Answer: The normalized dot product measures angle; larger values indicate greater model-space similarity (`retrieval._cosine_similarity`). Why: tests math. Follow-up: What about a zero vector? Avoid: calling similarity a probability.
10. **What is indexed?** Answer: Each chunk's nullable 384-dimensional vector in pgvector; migration 0002 creates HNSW cosine index. Why: checks implementation literacy. Follow-up: When will PostgreSQL use it? Avoid: promising every query uses the index.
11. **How are long chunks embedded?** Answer: `embed_documents` embeds overlapping model-token windows, averages normalized vectors and renormalizes. Why: exposes truncation handling. Follow-up: Can averaging dilute a small relevant section? Avoid: confusing cl100k and model tokenizer counts.
12. **What is BM25?** Answer: A lexical score combining term frequency saturation, inverse document frequency and document-length normalization (`bm25.BM25Index`). Why: tests sparse retrieval. Follow-up: What do k1 and b control? Avoid: treating it as semantic understanding.
13. **How are query terms tokenized?** Answer: Unicode regex word tokens of at least two characters, case-folded, without stemming. Why: reveals exact-match limitations. Follow-up: What happens to single-letter variables? Avoid: assuming language-aware tokenization.
14. **Why combine BM25 and dense?** Answer: Dense can capture paraphrases while BM25 can preserve exact identifiers; evaluate whether the combination helps your corpus. Why: tests complementarity. Follow-up: When could lexical retrieval hurt? Avoid: promising universal improvement.
15. **How are scores fused?** Answer: `hybrid_search` min-max normalizes each returned candidate list, assigns zero to missing entries and combines .55/.45 by default. Why: tests actual implementation. Follow-up: What happens when scores are identical? Avoid: saying it uses reciprocal rank fusion.

### Advanced retrieval and reranking

16. **What is a cross-encoder?** Answer: A model jointly scores a query and passage, usually enabling richer token interactions than independent embeddings but requiring inference per pair (`reranking.CrossEncoderReranker`). Why: tests ranking architecture. Follow-up: Why rerank only a shortlist? Avoid: saying it indexes passage vectors.
17. **Why rerank 20 to five?** Answer: It bounds expensive pair scoring while improving candidate ordering if the model works; defaults are configurable and require measurement. Why: checks latency/quality trade-offs. Follow-up: How do you select candidate_k? Avoid: implying the reranker finds absent chunks.
18. **What happens with a long passage?** Answer: Reranker tokenizes into overlapping windows and uses the maximum window score; NLI uses a similar technique. Why: tests model limits. Follow-up: Why can max pooling favor long chunks? Avoid: saying whole passages are jointly evaluated.
19. **Can fusion scores be compared across queries?** Answer: Not reliably: min-max scaling depends on each query's truncated candidates and equal-score lists map to one. Why: tests calibration. Follow-up: How would you set an abstention threshold? Avoid: presenting hybrid score as probability.
20. **What if a relevant chunk is not in the candidate union?** Answer: Reranking cannot recover it; increase first-stage recall or fix extraction/embedding/lexical retrieval. Why: tests pipeline bottlenecks. Follow-up: How would you diagnose the loss? Avoid: blaming generation first.
21. **Why not a separate vector database?** Answer: PostgreSQL already stores metadata and pgvector vectors, simplifying the stack and transactions for this implementation; a dedicated service might help if measured workload demands it. Why: tests infrastructure judgment. Follow-up: How would you benchmark the switch? Avoid: claiming PostgreSQL scales without limit.
22. **How would you reduce retrieval latency?** Answer: Profile each stage, avoid fetching all chunks and rebuilding BM25, tune candidate counts and index plans, batch/model optimize and measure accuracy effects. Why: tests prioritization. Follow-up: What is the quality cost of fewer candidates? Avoid: promising an unmeasured speedup.

### Evaluation and hallucination

23. **How do you prevent hallucinations?** Answer: The prompt restricts evidence and returns claims with IDs; membership and NLI checks remove unsupported claims, and the service can abstain. These controls reduce risk, not eliminate it. Why: probes safety and accuracy. Follow-up: How do you measure false acceptance? Avoid: claiming NLI proves truth.
24. **What is Recall@5?** Answer: The fraction of labeled relevant chunks recovered in the top five, averaged per question (`evaluation._recall`). Why: tests coverage. Follow-up: What if there are ten relevant chunks? Avoid: equating it with hit rate for multi-label cases.
25. **What is MRR?** Answer: Mean reciprocal rank of the first relevant item. Code compares hybrid full ranking with reranked candidate list. Why: tests ranking metrics. Follow-up: What if multiple relevant passages exist? Avoid: calling the reported value MRR@5.
26. **What is Precision@5?** Answer: The number of labeled relevant results among five divided by five; incomplete labels can underestimate precision. Why: tests evidence quality. Follow-up: What if only one chunk is labeled relevant? Avoid: reading 18% improvement as 18 percentage points without evidence.
27. **Is the citation score ground truth?** Answer: No. It is the fraction of attempted claim-citation pairs passing ID and thresholded NLI checks (`answering.py`); human review is needed. Why: probes metric validity. Follow-up: How are empty citations handled? Avoid: claiming 92% was independently measured.
28. **How does the code calculate faithfulness?** Answer: Internal score sums best NLI support for accepted claims and divides by all generated claims; aggregate excludes abstentions. Separate live Ragas faithfulness is different. Why: distinguishes proxies. Follow-up: How can selective abstention bias averages? Avoid: conflating the two metrics.
29. **How reliable are your evaluation metrics?** Answer: The smoke dataset is too small and synthetic for a production claim; the live runner requires labels but cannot verify review quality. Use representative held-out questions, complete labels, agreement checks and uncertainty. Why: tests scientific rigor. Follow-up: How would you avoid leakage? Avoid: treating CI passage as quality proof.
30. **Does this repo prove 78.4% to 89.7%?** Answer: No matching report, benchmark or methodology is present; README's separate smoke results and targets do not substantiate the supplied numbers. Why: tests honesty. Follow-up: What artifacts would establish the result? Avoid: repeating unverified resume metrics.
31. **How do you compare embedding models?** Answer: Freeze corpus/chunking, labels, query set and downstream settings; re-embed, compare paired retrieval and final-answer quality, latency, memory and costs. Respect the fixed 384-dimensional schema or migrate it. Why: tests experiment design. Follow-up: How do you quantify uncertainty? Avoid: mixing vector spaces.
32. **What does a 5% regression gate mean?** Answer: `regression_failures` fails below baseline × .95, a relative drop, for faithfulness or final-evidence recall. At .80 baseline, .76 passes. Why: tests metrics and CI. Follow-up: Is that statistically significant? Avoid: calling it five percentage points.

### Backend and production engineering

33. **What does the upload endpoint store?** Answer: Document metadata and page-aware chunk text/vectors; it hashes bytes for deduplication but does not persist the original PDF. Why: tests data lifecycle. Follow-up: How would you support reprocessing? Avoid: claiming object storage exists.
34. **How is a duplicate handled?** Answer: SHA-256 lookup returns the existing document and HTTP 200; unique DB index protects the hash, but concurrent requests may race and error. Why: tests idempotency. Follow-up: How should concurrent inserts be resolved? Avoid: claiming race-free behavior.
35. **What happens on provider failure?** Answer: `LLMProviderError` becomes 503; missing key yields an unavailable provider. Other failures can propagate, and no retry/circuit breaker is implemented. Why: tests reliability. Follow-up: What should be retried? Avoid: assuming all errors return 503.
36. **What does readiness prove?** Answer: `/health/ready` executes `SELECT 1`; it does not prove model availability, schema correctness or LLM reachability. Why: tests operational maturity. Follow-up: What dependencies belong in readiness? Avoid: equating liveness and full service health.
37. **How are requests observed?** Answer: Prometheus counts status and latency, tokens and query failure stages; optional Langfuse traces capture stages and content (`observability.py`). Why: tests debugging. Follow-up: What are the privacy and retention implications? Avoid: asserting a built-in cost metric.
38. **What do tests actually prove?** Answer: SQLite with fake models exercises route behavior and logic; it does not validate pgvector/HNSW, actual model quality or full production integrations (`tests/conftest.py`). Why: tests evidence quality. Follow-up: What integration test would you add? Avoid: equating unit coverage with accuracy.

### Architecture and design decisions

39. **How would you scale to 10,000 documents?** Answer: Measure chunk count, request mix and p95; add durable asynchronous ingestion, tenant isolation, persistent lexical index, efficient scoped vector queries and capacity planning. Validate accuracy and failure handling under load. Why: tests systems thinking. Follow-up: How do you handle updates and reindexing? Avoid: asserting a specific capacity without measurements.
40. **What happens with tables or poor extraction?** Answer: pypdf extracts plain text without a table/layout parser or OCR; ordering and structure can be wrong, and completely textless PDFs are rejected. Detect extraction quality and evaluate table/OCR approaches against labeled documents. Why: tests data quality. Follow-up: How do you cite a specific cell? Avoid: assuming a page citation proves accurate extraction.

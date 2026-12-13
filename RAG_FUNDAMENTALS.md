# RAG fundamentals

## What RAG changes

Retrieval-augmented generation supplies external evidence at inference time. It is useful when knowledge changes, must be attributable, or exceeds a prompt budget. Alternatives include full-context prompting, fine-tuning (changes model behavior but does not inherently provide current cited facts), keyword search without generation, or structured database queries. RAG does not guarantee accuracy: errors can originate in extraction, chunking, retrieval, generation or validation. This project executes `hybrid_search → rerank_hits → OpenAIResponsesProvider → validate_and_build_answer`.

## Chunks and context

The chosen 500–800 **cl100k** tokens trade context against embedding specificity and prompt cost; 80-token overlap reduces boundary losses but duplicates information and costs space. These are configurable defaults, not proven universal optimum. `TokenChunker._chunk_page` prefers the last paragraph or sentence boundary after 500 tokens before the 800-token limit; overlap is within each page, with shorter final/page chunks possible. It never combines pages, so a claim crossing a page can lose continuity. Model tokenizers differ from cl100k; the embedding, reranking and NLI adapters window again in their own tokens. The generation path simply sends the top-k full chunks: it has **no explicit model-specific context budget**, deduplication or prompt compression.

## Embeddings and cosine

A bi-encoder maps text into a vector so related passages can be found through vector similarity. Cosine is `cos(q,d) = (q·d)/(||q|| ||d||)`. For normalized vectors it is the dot product. Example: [1,0] and [0.8,0.6] have cosine .8. `SentenceTransformerEmbedder.embed_documents` averages window embeddings and normalizes; `embed_query` uses the same encoder. Proximity represents what the model learned, not proof, and an embedding model/version change can make stored vectors incompatible even if dimensions match.

## Sparse and dense retrieval

Dense retrieval can match paraphrases; BM25 rewards exact words and can retain rare identifiers. The implementation tokenizes case-insensitively with a regex, without stemming; single-character terms are excluded. `BM25Index.search` computes for every query token:

`BM25(q,d) = Σ IDF(t) * f(t,d)(k1+1) / [f(t,d)+k1(1-b+b|d|/avgdl)]`

`IDF(t)=ln(1+(N-df(t)+0.5)/(df(t)+0.5))`. Here `f` is term frequency in a chunk, `df` the number of chunks containing the term, and `|d|/avgdl` adjusts for length. Repetition saturates; a rare term receives more weight. Repeated query terms are counted repeatedly by this implementation.

`hybrid_search` separately min-max scales scores within each top-candidate list, then combines `.55*d + .45*b` by default. Missing members contribute zero and equal-valued lists normalize to one. Example: normalized dense .8 and BM25 .4 yield .62. This is score fusion, not reciprocal rank fusion; weights and normalization need validation and can change when the candidate pool changes. It does not make retrieval statistically calibrated.

## Reranking and NLI

Bi-encoders independently embed query and passages, enabling precomputation and vector indexing. A cross-encoder jointly processes each pair, enabling richer interactions but requiring expensive inference for every candidate. `CrossEncoderReranker.score` scores windows and uses the maximum per chunk; that can find a small useful span but can also inflate scores for long chunks. The default first stage returns 20 candidates and keeps 5. Reranking cannot recover a relevant item absent from the candidate pool.

`NLISupportValidator.score` is a different cross-encoder: it treats each passage as premise and claim as hypothesis, reads the model's entailment probability, and takes the maximum over windows. `validate_and_build_answer` requires ≥.5 for each retained claim-citation pair. This is an imperfect heuristic; high NLI scores do not prove truth or guarantee a correctly read table, and multi-document reasoning is not jointly validated.

## Prompt, citations and hallucinations

`llm._SYSTEM_PROMPT` tells the model to treat evidence as untrusted data and return atomic claims with evidence IDs, or abstain. `responses.parse` applies `GeneratedAnswer` schema. The server checks ID membership and support, then writes citation numbers and page metadata itself. This limits fabricated IDs and unsupported statements but does not eliminate prompt injection or hallucination. The returned `faithfulness_score` is a mean of NLI-derived support probabilities with unsupported claims contributing zero, **not** a human-verified hallucination rate; `confidence` is a heuristic minimum with sigmoid-transformed reranker scores, not a calibrated probability.

Retrieval evaluation asks whether labeled evidence appears at useful ranks; generation evaluation asks whether answers are supported, correct, relevant and complete. Good retrieval does not ensure correct generation, and a fluent or supported answer can still miss the user's question. Formulas, differences in the two evaluators, and claim audit are in [EVALUATION_AND_METRICS.md](EVALUATION_AND_METRICS.md).

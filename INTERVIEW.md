# Interview preparation

## One-minute walkthrough

CareerLens separates what a candidate knows from what they want next. The retriever turns text into weighted vectors, optionally adds MiniLM embeddings, and compares those vectors against job descriptions. A reranker combines goal similarity, profile similarity and listed skill coverage while applying explicit constraints. The agent presents the source profile excerpts, remembers dismissed roles, and lets the candidate simulate learning missing skills without editing their actual evidence. The default offline agent handles explicit preference commands. An optional LLM converts natural-language preference changes into validated tool calls. The development benchmark compares retrieval against exact keyword overlap; it is deliberately small and synthetic.

## Questions to be ready for

**Why not just send all jobs to an LLM?** Cost, latency, context limits and inconsistent ranking. Retrieve a shortlist first, rerank it, and use the model only where language understanding adds value.

**What is cosine similarity?** Dot product divided by both vector magnitudes; compares direction rather than raw magnitude. Dense encoders can place semantically similar text near each other even if they use different words. Sparse concepts are easier to debug but limited by aliases.

**How does agent memory work?** Browser local storage holds explicit preferences, profile text, dismissed jobs and hypothetical skills. The optional LLM receives the structured preferences on each conversational request. This is not server-side long-term conversation storage.

**How do you prevent hallucinations?** Job facts come from the catalog; evidence excerpts come from user text. Tool arguments are validated and actions bounded. This does not guarantee the LLM correctly interprets preferences or that skill mentions prove competency.

**How do you evaluate?** Recall@3 asks what fraction of relevant records are in the top three. MRR measures the reciprocal rank of the first relevant record. Our 8-query synthetic development set is only a smoke test. Next, obtain independent labels, test hard constraints and negation, benchmark dense retrieval, and evaluate tool argument correctness using live models.

**How would you handle millions of daily-changing jobs?** Use incremental ingest and deduplication, pgvector HNSW or another ANN index, cached embeddings for unchanged records, lexical+dense retrieval, and a small reranking candidate set. Track index freshness, p95 latency and recall. These are proposed improvements, not implemented scale claims.

## Live demo sequence

- Start the local server. Show a natural language query and its top results.
- Open evidence and explain the scoring equation.
- Dismiss a role and refresh the browser to show preference persistence.
- Check a skill gap; show that projected scores change while evidence stays unchanged.
- Enter `remote only; focus on search engineering` and inspect the trace; if a real provider is configured, demonstrate the LLM tool calls.
- Export an evidence-only application kit and inspect the evaluation lab.
- Run unit tests and evaluation script. Explain why the synthetic benchmark is not a production result.

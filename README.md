# CareerLens AI

**A career-intent search agent with auditable matches and counterfactual skill planning.**

CareerLens is an independent portfolio prototype for the problem of matching people to jobs based on what they want next, not merely what they have done. It is not affiliated with Elip or any of the synthetic employers in the demo.

## Demo in 60 seconds

```bash
python app.py
```

Open **http://127.0.0.1:8000**. No dependencies, account, API key, or model download are needed for the default demo. Python 3.10+.

1. Use the sample candidate or paste a redacted profile.
2. Search for `build autonomous assistants and search by meaning` rather than exact job titles.
3. Inspect a match's skill evidence and three score components.
4. Dismiss an unwanted role; the browser remembers the preference.
5. Select a missing skill in the what-if simulator. The projected ranking changes, but the actual evidence does not.
6. Enter `remote only; focus on search engineering` in the conversational agent. Offline mode handles explicit commands; optional LLM mode uses actual model tool calls.
7. Open the application kit to export profile excerpts and interview prompts. Inspect the evaluation lab for measured retrieval quality.

## Why this is different

- **Intent versus evidence:** desired work and observed profile mentions are scored separately. Interest in a technology does not automatically add it to the resume.
- **Counterfactual ranking:** the candidate can estimate how learning a skill would change fit without claiming they already know it.
- **Inspectable agent:** explicit tool calls, profile excerpts, constraints and stop conditions; explanations are based on retrieved records rather than fabricated job facts.
- **Evidence-only application kit:** export relevant profile excerpts and interview prompts without adding skills the candidate has not claimed.
- **Evaluation lab:** inspect Recall@3, MRR and query-level results live in the dashboard.
- **Feedback and memory:** goal, work mode, role type, dismissed IDs and hypothetical skills persist in browser local storage. Clear them with one click. No server-side user accounts.

## Architecture

```mermaid
flowchart LR
  U[Candidate dashboard] --> P[Browser preference memory]
  P --> A[HTTP API]
  A --> L[Optional LLM tool planner]
  L --> V[Validated preference update]
  V --> R[Retrieval and ranking]
  A --> R
  J[(Synthetic job catalog)] --> R
  R --> E[Evidence and gap audit]
  E --> C[Counterfactual simulation]
  C --> U
```

### Retrieval

The default index uses a transparent synonym/concept dictionary and weighted sparse term vectors with cosine similarity. It is **not** a pretrained embedding model. Optional MiniLM embeddings provide dense semantic retrieval, blended with the sparse score; the job vectors are computed once at startup. The exact search is linear in the number of jobs (and vector dimension); this prototype is not built for millions of postings.

### Ranking

`score = 100 × (0.35 × profile_similarity + 0.30 × goal_similarity + 0.35 × skill_coverage)`

Work mode, role level and dismissed job IDs are hard filters. Evidence is a verbatim profile excerpt where a skill alias is detected, not independent verification of a skill. Alias detection can misread negation or context; a production system needs assertion extraction and user confirmation. Scores are heuristic relevance, **not hiring probabilities**. The hypothetical score increases only the skill coverage component; it does not modify the actual profile or its similarity score.

### Optional neural embeddings

```bash
python -m pip install -r requirements-dense.txt
```

Linux/macOS: `ROLE_RADAR_DENSE=1 python app.py`  
PowerShell: `$env:ROLE_RADAR_DENSE='1'; python app.py`

The first run downloads `sentence-transformers/all-MiniLM-L6-v2`. Run `python evaluate.py --dense` to evaluate this mode. Dense mode requires compatible Python/PyTorch dependencies and model access; not tested in the supplied environment.

### Offline commands and optional LLM tool calling

The default conversational control understands explicit commands such as `remote only`, `hybrid only`, `internships only`, `any work mode`, and `focus on search engineering` (separate directives with semicolons). This is a deterministic parser, not a language model. Ambiguous filters are preserved.

Set server environment variables, never commit API keys:

| Variable | Value |
|---|---|
| `LLM_API_KEY` | Your provider API key |
| `LLM_BASE_URL` | OpenAI-compatible HTTPS endpoint; defaults to `https://api.openai.com/v1` |
| `LLM_MODEL` | Tool-capable chat model; defaults to `gpt-4.1-mini` |

Restart the app. The conversational control sends the explicit message and existing goal/mode/level to the provider; it does not send the full resume field. The model calls `update_preferences` and `search_jobs`. Arguments are validated, iterations are bounded and no application can be submitted. Model output prose is not used to invent explanations. The tool loop is covered by mocked tests; live provider compatibility and output quality are not verified. The model can still misinterpret preferences: inspect the updated fields before relying on them.

## API

- `GET /api/health` — retrieval mode and whether LLM is configured.
- `GET /api/evaluation` — live sparse development benchmark, including query-level rankings.
- `POST /api/match` — ranked jobs, matched/missing skills, evidence, hypothetical scores, learning plan and trace.

Example request:

```json
{"profile":"Built Python APIs with SQL", "goal":"search by meaning", "mode":"Remote", "level":"Intern", "excluded":[], "learning":["embeddings"]}
```

Add `message` to request a conversational preference update in offline or LLM mode.

## Evaluation and testing

```bash
python -m unittest discover -s tests -v
python evaluate.py
```

Development benchmark: 8 manually labeled queries against 12 synthetic jobs. The keyword baseline achieves Recall@3 **0.875**, while concept-aware retrieval achieves **1.000**; both achieve MRR **1.000**. See `evaluation.json` for query-level results. Labels and synonym rules were developed together, so these numbers are illustrative, not evidence of generalization. Dense embeddings and actual LLM generation were not benchmarked. CI repeats 16 engine and HTTP integration tests plus the sparse retrieval benchmark.

## Docker

```bash
docker build -t careerlens .
docker run --rm -p 127.0.0.1:8000:8000 careerlens
```

The container uses the zero-dependency mode and a non-root user. It is a local demo, not a public multi-user service. Before public deployment add authentication, rate limiting, HTTPS, request timeouts, secrets management, and appropriate privacy controls. Docker build is provided but not exercised here.

## Scaling design (future work)

- Store jobs and job versions in PostgreSQL; deduplicate on source and external ID. Update changed postings incrementally; expire removed jobs.
- Use pgvector HNSW for approximate nearest-neighbor retrieval plus lexical search. Cache document embeddings by content hash and model version.
- Apply filters and rerank only a bounded shortlist. Evaluate approximate recall and p95 latency against exact search.
- Persist opt-in preferences with authenticated accounts and retention/deletion controls. Add event-based feedback, idempotent ingestion jobs, monitoring and retries.
- Build an independent labeled query set, evaluate preference adherence and explanation faithfulness, and compare models by quality, cost, and latency.

See `INTERVIEW.md` for the tradeoffs and a short demo script. Review the code, run the app yourself, and be transparent about AI assistance when describing the project.

# Cognitive memory corrective revision

## Changes
- Added facts.py for structured personal predicates, question/command identification, and normalized fact matching.
- Query resolver prioritizes speech acts over uncertain classifier decisions and splits compound questions.
- Extractor preserves original source and separates supported personal facts into atomic records with metadata.
- Lifecycle matches structured facts by normalized predicate/object, uses explicit change cues to supersede older records, and prevents generic similarity from merging unrelated structured records.
- Retriever filters requested predicate and temporal status before ranking, removes conversational noise and stop-word-only matches, restricts graph evidence to selected accessible memories, and prevents historical expansion on ordinary recall.
- Graph ingests personal structured relationships and no longer unconditionally seeds the User node.
- Orchestrator prevents query writes, retains conversation history, and attempts to resolve "answer my question" using recent same-session questions.
- Local response synthesis answers supported personal predicates directly, acknowledges ambiguous active facts, and abstains when no evidence exists.
- Remote synthesis reports actual provider or fallback; no unfiltered digital twin snapshot is sent to the model.
- SentenceTransformer explicit loading can download missing model and fails honestly; startup re-embeds records whose model version differs.
- MCP import handles the installed FastMCP SDK variant. Existing dashboard and features remain.

## Verification
51 pytest cases passed: 12 original cases and 39 new parameterized regression cases. These are controlled tests, not a general benchmark of memory accuracy. Tests used local persistent JSON, deterministic hashing, FAISS, BM25, NetworkX and local-rule synthesis. They include cross-session recall, reopening the persisted data, temporal graph, duplicate merge, user isolation between requested user IDs, missing information, command rejection, API and MCP functions, and a benchmark harness smoke test. No real MongoDB server, Ollama model, or SentenceTransformer checkpoint was available for live verification. User ID scoping is not equivalent to authenticated tenant authorization.

## Remaining limitations
- Structured extraction is conservative and supports a limited set of personal predicates; broad natural-language and novel domains require a validated learned extraction/routing pipeline.
- Explicit changes for concurrent facts may still require more nuanced clarification; corrections versus chronological changes are not fully modeled.
- Generic recall relevance remains heuristic. Confidence is not calibrated.
- Existing data may contain polluted, unstructured, or conflicting records. The revision does not delete or migrate that data automatically; start a new test user or fresh project folder. A legacy migration needs an audited selection of records.
- Remote LLM outputs are not independently verified for every claim. Do not treat the XAI panel as hidden model reasoning.
- No production authentication, multi-process transaction consistency, scalability, or full frontend interaction verification is claimed.
- The original benchmark is preserved but no general accuracy or latency advantage is claimed from these regression tests.

Frontend dependency installation and production build also succeeded (Vite; non-blocking bundle-size warning). No interactive browser review was performed.

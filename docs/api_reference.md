# AgentMind API & MCP Reference

## REST API Endpoints (FastAPI)

### Chat, Conversations & Workflows
- `POST /api/chat` — Run the 14-step cognitive workflow (`{ user_id, session_id, message, include_historical, token_budget }`).
- `GET /api/conversations?user_id=...` — Retrieve persisted turns grouped by session.
- `GET /api/workflows?user_id=...` — List persisted workflow execution traces and step timings.
- `GET /api/workflows/{trace_id}` — Fetch detailed workflow trace and XAI evidence.

### Memory Vault & Memory DNA
- `GET /api/memories?user_id=...&memory_type=...&storage_tier=...&q=...` — Filter and inspect memories.
- `POST /api/memories` — Explicitly retain a validated Memory DNA record.
- `POST /api/memories/search` — Execute 6-channel hybrid search with RRF and token budget.
- `GET /api/memories/{memory_id}` — Inspect full Memory DNA metadata.
- `PATCH /api/memories/{memory_id}` — Update content, pin state, tier, or retention policy.
- `DELETE /api/memories/{memory_id}` — Explicit cascading delete across document store, FAISS, KG, and derived records.
- `POST /api/memories/maintenance` — Trigger expiration, decay archiving, and `L2 -> L4` consolidation.

### Temporal Knowledge Graph
- `GET /api/graph?user_id=...&include_historical=true` — Retrieve entities, bi-temporal relations, and contradictions.
- `GET /api/graph/temporal?user_id=...&predicate=...` — Query temporal relation slices.
- `POST /api/graph/contradictions/{contradiction_id}/resolve` — Mark a contradiction verified.

### Cognitive Intelligence & Health
- `GET /api/episodes` — Segmented episodes and hierarchical topic nodes.
- `GET /api/twin` / `PATCH /api/twin` — Read or update Digital Twin profile.
- `GET /api/reflection` — Experience replay log and candidate/validated lessons.
- `POST /api/feedback` — Submit user rating/correction to trigger Reflection Engine.
- `POST /api/reflection/lessons/{lesson_id}/validate` — Approve or reject a candidate lesson.
- `GET /api/health-dashboard` — Real-time Memory Health metrics & actionable recommendations.
- `POST /api/health-dashboard/action/{action_key}` — Execute maintenance (`merge_duplicates`, `consolidate`, `validate_lessons`).
- `GET /api/analytics` — Enterprise analytics aggregations and turn latency/token time-series.
- `GET /api/settings` / `PATCH /api/settings` — Read/update runtime LLM provider, token budget, and ambiguity margin.
- `GET /api/audit` — Security and mutation audit log.
- `POST /api/benchmarks/run` / `GET /api/benchmarks/latest` — Run and read 4-way evaluation benchmarks.

## MCP Tools (`backend/mcp_server.py`)

Exposed via `mcp.server.mcpserver.MCPServer` with optional `api_key` authorization and `user_id` isolation:
1. `memory_retain`
2. `memory_recall`
3. `memory_search`
4. `memory_update`
5. `memory_reflect`
6. `memory_profile`
7. `memory_forget`
8. `memory_health`

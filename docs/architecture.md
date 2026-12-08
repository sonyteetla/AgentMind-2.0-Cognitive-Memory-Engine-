# AgentMind Architecture & Reference Mapping

## 1. End-to-End 14-Step Cognitive Workflow

```mermaid
flowchart TD
    IN["1. Input & 2. Validation + Fast L1/L2 Hydration"] --> NER["3. Entity Extraction (NER)"]
    NER --> INT["4. Intent & Novelty Classification"]
    INT --> RES["5. Context & Pronoun Resolution"]

    RES -->|MULTI_INTENT| SUB["Dependency-Ordered Decomposition<br/>(Updates First, Then Queries)"]
    RES -->|AMBIGUOUS| CLAR["Return Targeted Clarification"]
    RES -->|OUT_OF_SCOPE| OOS["Return Scope Boundary"]
    RES -->|MEMORY_UPDATE| UPD["Extract -> Version/Supersede KG -> Twin"]
    RES -->|SUCCESS| PLAN["6. Retrieval Planning (Twin Prefetch + Reflection Boost)"]

    PLAN --> RET["7. 6-Channel Hybrid Retrieval + 8. RRF & DNA Rerank"]
    RET --> VER{"9. Evidence Verification"}
    VER -->|NO_EVIDENCE & Retry Budget > 0| RET2["Bounded Expanded Retrieval (L4 + Archived + Historical)"]
    RET2 --> VER2{"Evidence Sufficient?"}
    VER2 -->|No| NONE["NO_EVIDENCE Response + Candidate Reflection"]
    VER2 -->|Yes| GEN["10. Grounded Response Generation"]
    VER -->|Yes| GEN

    GEN --> EXT["11. Memory Extraction -> 12. Lifecycle (ADD/MERGE/SUPERSEDE)"]
    EXT --> EP["Episodic Segmentation & Twin Sync"]
    EP --> REFL["13. Experience Replay & 14. Reflection Logging"]
    REFL --> XAI["Persist WorkflowTrace + XAI DecisionTrace"]
```

## 2. Database & Storage Architecture

- **Document Store (`backend/storage/document_store.py`)**:
  - Connects to **MongoDB** via `pymongo` when reachable (`AGENTMIND_STORAGE_MODE=auto|mongodb`), creating indexes on `memories`, `kg_entities`, `kg_edges`, and `decision_traces`.
  - Falls back seamlessly to `LocalDocumentStore` (`data/collections/*.json`) with atomic file replacement and full Mongo-style query filter evaluation (`$in`, `$nin`, `$gte`, `$lte`, `$regex`, dotted paths).
- **Vector Index (`backend/storage/vector_store.py`)**:
  - **FAISS `IndexFlatIP`** over L2-normalized 384-d vectors, persisted to `data/faiss/memories.index` + `memories_meta.json`, enforcing strict per-`user_id` filtering and clean index rebuild on deletion/supersession.
- **Temporal Graph (`backend/storage/graph_store.py`)**:
  - **NetworkX `MultiDiGraph`** hydrated from `kg_entities` and `kg_edges` collections, supporting multi-hop shortest-path traversal and bi-temporal filtering (`valid_from`, `valid_to`, `invalidated_at`, `is_current`).

## 3. Reference Architecture Inspiration Mapping

| Reference Project | Architectural Principle Adopted in AgentMind |
| :--- | :--- |
| **Hindsight** | Reflective experience replay loop, failure post-mortems, and evidence-backed lessons that boost future retrieval rather than mutating LLM weights. |
| **Graphiti** | Bi-temporal Knowledge Graph edges (`valid_from`, `valid_to`, `invalidated_at`, `superseded_by_id`) preserving historical facts while resolving exclusive-predicate contradictions. |
| **Nemori** | Topic-aware episodic segmentation (`EpisodicManager`) and background consolidation from `L2` episodes into `L4` summaries. |
| **Memory Indexer** | Multi-strategy hybrid indexing combining dense vectors, BM25 lexical search, entity indexes, and metadata filtering. |
| **Engram** | Structured Memory DNA metadata separating independent `importance_score`, `confidence_score`, and `freshness_score` decay dynamics. |
| **ChatIndex** | Hierarchical topic -> episode summary navigation so queries retrieve compact summaries before expanding raw conversation history. |
| **Serverless Workflow Manager** | Modular, step-timed, state-aware 14-step workflow orchestrator with graceful step recovery and idempotency keys. |
| **DuoAttention / InfLLM / EM-LLM** | Conceptual inspiration for tiered working (`L1`) vs. long-term (`L3`/`L4`) context budgeting and episodic boundary detection under strict token budgets. |

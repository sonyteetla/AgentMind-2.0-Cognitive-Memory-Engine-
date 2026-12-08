# AgentMind — Agentic Cognitive Memory Engine (v2.0)

AgentMind is a standalone, modular, extensible cognitive memory infrastructure built for AI agents. It enables agents to **retain, retrieve, organize, update, consolidate, forget, reflect, and explain** knowledge across sessions using six cognitive memory types, four storage tiers, Memory DNA metadata, a Temporal Knowledge Graph, hybrid retrieval with Reciprocal Rank Fusion, and Explainable AI telemetry.

---

## Key Capabilities

- **6 Cognitive Memory Types**: `working`, `episodic`, `semantic`, `procedural`, `reflective`, `profile`
- **4 Logical Storage Tiers**: `L1` (Working), `L2` (Short-Term), `L3` (Long-Term), `L4` (Consolidated)
- **Orthogonal Lifecycle Policies**: `permanent`, `temporary`, `ephemeral`, `reinforced`, `archived` with pinned protection and cascading delete
- **Memory DNA**: Structured metadata tracking independent `importance_score`, `confidence_score`, `freshness_score`, validity windows, entity links, provenance, and version lineage
- **Intelligent Query Resolution**: Input sanitization, coreference/pronoun resolution, spaCy/domain NER, multi-intent decomposition, ambiguity & out-of-scope detection, and `SUCCESS` / `AMBIGUOUS` / `MULTI_INTENT` / `OUT_OF_SCOPE` / `NO_EVIDENCE` / `MEMORY_UPDATE` routing
- **6-Channel Hybrid Retrieval + RRF**: Semantic FAISS + BM25 + Entity + Temporal KG Traversal + Temporal Filter + Hierarchical Summaries, fused with RRF and DNA-weighted reranking within a configurable token budget
- **Temporal Knowledge Graph**: Subject-Predicate-Object triples with bi-temporal validity (`valid_from`, `valid_to`, `invalidated_at`), contradiction detection, and automatic fact supersession
- **Reflection Engine & Digital Twin**: Experience replay, evidence-backed candidate/validated lessons, and an editable Digital Twin separating confirmed facts from inferred/predictive context
- **Enterprise Frontend + MCP Server**: 10+ interactive React/Recharts tabs plus 8 authenticated MCP tools

---

## Environment & Setup

See [START_HERE.md](START_HERE.md) for the corrected build's Windows setup,
test sequence, and optional model/database configuration.

For revision details and known limitations see [revision report](docs/revision_report.md).

---

## Demonstration Scenarios (Try in AI Workspace)

1. **Multi-Memory Extraction**: `"I completed my Java project yesterday, and from now on I want to focus on Python and AI."` -> Splits into `Episodic` (completed Java project) + two `Profile` goal memories (`Python`, `AI`).
2. **Temporal Contradiction & Historical Recall**:
   - Turn 1: `"I am working as a customer support executive but my goal is to become an AI developer."`
   - Turn 2: `"Actually I switched to working as an AI engineer."`
   - Turn 3: `"What is my current role?"` -> returns `AI engineer`.
   - Turn 4 (toggle *Include Historical Facts*): `"What role did I previously work in?"` -> returns `customer support executive`.
3. **Ambiguity & Out-of-Scope Gating**: Send `"Fix it"` (`AMBIGUOUS`) or `"Order a pizza"` (`OUT_OF_SCOPE`).
4. **Reflection & Correction**: Submit *Incorrect / Correct* feedback on any response in the XAI Evidence Panel to watch the Reflection Engine update the erroneous memory and create a validated lesson.

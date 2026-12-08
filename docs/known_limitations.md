# Implemented Features, Environment Notes & Known Limitations

## Implemented Features
- Complete 6-type, 4-tier cognitive memory model with orthogonal retention policies and Memory DNA metadata.
- Persistent MongoDB (`pymongo`) repository with automatic `LocalDocumentStore` JSON fallback, FAISS `IndexFlatIP` vector store, and NetworkX bi-temporal Knowledge Graph.
- Hybrid 6-channel retrieval (Semantic + BM25 + Entity + Graph + Temporal + Hierarchical) fused via RRF and DNA-weighted reranking under a strict token budget.
- 14-step modular orchestrator with `SUCCESS`, `AMBIGUOUS`, `MULTI_INTENT`, `OUT_OF_SCOPE`, `NO_EVIDENCE`, and `MEMORY_UPDATE` routing, bounded retrieval retry, idempotent writes, and step recovery.
- Reflection Engine with experience replay & evidence-backed lessons, Digital Twin separating confirmed vs. inferred/predictive state, XAI telemetry panel, Memory Health Dashboard, 10-view React + Recharts UI, 8-tool MCP server, Pytest suite, and 4-way benchmark harness.

## Environment Adaptations & Known Limitations
1. **Python Version**: The Windows launcher registered `C:\Python312\python.exe` without the binary present on disk, so the virtual environment uses **Python 3.13** with verified binary wheels for `faiss-cpu`, `scikit-learn`, `onnxruntime`, `spacy`, `pymongo`, `fastapi`, and `mcp`.
2. **MongoDB Service**: No local `mongod` service was installed on the host. `AGENTMIND_STORAGE_MODE=auto` transparently uses `LocalDocumentStore` unless `AGENTMIND_MONGODB_URI` points to a running MongoDB instance.
3. **Offline Embedding & spaCy Model Defaults**: When `all-MiniLM-L6-v2` (SentenceTransformers) or `en_core_web_sm` (spaCy) are not pre-cached locally, `EmbeddingEngine` falls back cleanly to a deterministic 384-d synonym-aware hashing projection (`hash-384-v1`) and `EntityExtractor` uses deterministic technical/domain NER. Setting `AGENTMIND_EMBEDDING_BACKEND=sentence_transformers` or downloading `en_core_web_sm` upgrades both immediately with zero code changes.
4. **Calibrated Classifier & LOF Thresholds**: Consistent with the requirement not to fabricate calibrated scores, `IntentClassifier` sets `confidence_calibrated=True` and activates `LocalOutlierFactor(novelty=True)` once at least 24 labeled samples (and >=3 per class) are present; otherwise `confidence` is reported honestly as `None` (`uncalibrated`).
5. **LLM Provider**: Defaults to `local_rule` (zero-dependency grounded synthesis) so no API key is assumed. Switchable at runtime via `/api/settings` or `.env` to `ollama` or `openai_compatible`.
6. **Deferred Optimizations**: Custom KV-cache sparse attention (`DuoAttention`) and custom `MicroBERT` pretraining are deferred as unnecessary overhead at current single-node memory scale; Graphiti server integration is a clean swap behind `TemporalGraphStore` when multi-million-edge graph scale is needed.

"""Hybrid memory retrieval engine: Semantic + BM25 + Entity + Graph + Temporal + Hierarchical + RRF + Reranking."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone

from rank_bm25 import BM25Okapi

from backend.engine.facts import COMMAND, fact_key, predicate_for_query, historical, content_tokens
from backend.engine.lifecycle import MemoryLifecycleManager
from backend.engine.security import is_memory_accessible
from backend.engine.temporal_kg import TemporalKnowledgeGraph
from backend.ml.embeddings import EmbeddingEngine
from backend.ml.ner import EntityExtractor
from backend.schemas.cognitive import EpisodeRecord
from backend.schemas.memory import MemoryDNA, MemoryStatus, StorageTier, utc_now
from backend.schemas.query import RetrievedMemoryItem
from backend.storage.vector_store import VectorStore


def _estimate_tokens(text: str) -> int:
    """Fast token count approximation (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4)


class HybridRetriever:
    """Fuses 6 retrieval channels with Reciprocal Rank Fusion and token-budgeted reranking."""

    def __init__(
        self,
        lifecycle: MemoryLifecycleManager,
        vector_store: VectorStore,
        embedder: EmbeddingEngine,
        ner: EntityExtractor,
        kg: TemporalKnowledgeGraph,
    ) -> None:
        self._lifecycle = lifecycle
        self._vectors = vector_store
        self._embedder = embedder
        self._ner = ner
        self._kg = kg

    def retrieve(
        self,
        user_id: str,
        session_id: str,
        query: str,
        top_k: int = 8,
        token_budget: int = 1800,
        memory_types: list[str] | None = None,
        storage_tiers: list[str] | None = None,
        include_archived: bool = False,
        include_historical: bool = False,
        time_start: datetime | None = None,
        time_end: datetime | None = None,
        requester_roles: list[str] | None = None,
        predictive_boost_ids: list[str] | None = None,
        reflection_boost_keywords: list[str] | None = None,
        episodes: list[EpisodeRecord] | None = None,
    ) -> tuple[list[RetrievedMemoryItem], list[str], list[str], int]:
        """Execute hybrid retrieval and return (items, graph_facts, episode_summaries, tokens_used)."""
        all_memories = self._lifecycle.list_memories(
            user_id=user_id,
            include_inactive=include_archived or include_historical,
            limit=1000,
        )

        # Pre-filter by permission, validity, type, tier, and status BEFORE scoring
        eligible: dict[str, MemoryDNA] = {}
        now = utc_now()
        predicate = predicate_for_query(query) if re.search(r"\b(?:i|my|me|user)\b", query, re.I) else None
        past = historical(query)
        for mem in all_memories:
            if COMMAND.fullmatch(mem.content.strip()):
                continue
            if mem.expires_at and not mem.pinned and mem.expires_at.replace(tzinfo=mem.expires_at.tzinfo or timezone.utc) <= now:
                continue
            if predicate:
                key = fact_key(mem)
                if not key or key[0] != predicate:
                    continue
                if past and mem.status != MemoryStatus.SUPERSEDED:
                    continue
                if not past and mem.status != MemoryStatus.ACTIVE:
                    continue
            if mem.status == MemoryStatus.DELETED or mem.status == MemoryStatus.EXPIRED:
                continue
            if mem.status == MemoryStatus.ARCHIVED and not include_archived:
                continue
            if mem.status == MemoryStatus.SUPERSEDED and not include_historical:
                continue
            if memory_types and mem.memory_type.value not in memory_types:
                continue
            if storage_tiers and mem.storage_tier.value not in storage_tiers:
                continue
            if not is_memory_accessible(mem, user_id=user_id, session_id=session_id, requester_roles=requester_roles):
                continue
            if time_start or time_end:
                ts = mem.valid_from.replace(tzinfo=timezone.utc) if mem.valid_from.tzinfo is None else mem.valid_from
                if time_start and ts < time_start:
                    continue
                if time_end and ts > time_end:
                    continue
            eligible[mem.memory_id] = mem

        if not eligible:
            return [], [], [], 0

        channel_ranks: dict[str, dict[str, int]] = defaultdict(dict)
        channel_scores: dict[str, dict[str, float]] = defaultdict(dict)

        # 1. Semantic Vector Retrieval (FAISS)
        q_vec = self._embedder.embed(query)
        sem_hits = [(mid, sim) for mid, sim in self._vectors.search(q_vec, user_id, top_k=25) if mid in eligible]
        # Also score eligible historical/archived memories directly if FAISS only holds active ones
        if include_archived or include_historical:
            seen_sem = {m for m, _ in sem_hits}
            for mid, mem in eligible.items():
                if mid not in seen_sem and mem.embedding:
                    sim = self._embedder.cosine_similarity(q_vec, mem.embedding)
                    if sim > 0.12:
                        sem_hits.append((mid, sim))
            sem_hits.sort(key=lambda x: x[1], reverse=True)

        for rank, (mid, sim) in enumerate(sem_hits[:15], start=1):
            if sim > 0.08:
                channel_ranks[mid]["semantic"] = rank
                channel_scores[mid]["semantic"] = round(sim, 4)

        # 2. BM25 Keyword Retrieval (with positive-IDF smoothing for small corpora)
        mem_list = list(eligible.values())
        corpus = [sorted(content_tokens(m.content)) for m in mem_list]
        q_tokens = sorted(content_tokens(query))
        q_token_set = set(q_tokens)
        if corpus and q_tokens and any(corpus):
            bm25 = BM25Okapi(corpus)
            raw_bm25 = bm25.get_scores(q_tokens)
            bm25_paired: list[tuple[str, float]] = []
            for i, mem_item in enumerate(mem_list):
                sc = float(raw_bm25[i])
                if sc <= 0.0:
                    # Fallback lexical overlap when small corpus makes BM25 IDF <= 0
                    overlap = len(q_token_set & set(corpus[i]))
                    if overlap > 0:
                        sc = overlap / max(1, len(q_token_set))
                if sc > 0.0:
                    bm25_paired.append((mem_item.memory_id, sc))
            bm25_paired.sort(key=lambda x: x[1], reverse=True)
            max_bm = bm25_paired[0][1] if bm25_paired else 1.0
            for rank, (mid, sc) in enumerate(bm25_paired[:15], start=1):
                channel_ranks[mid]["bm25"] = rank
                channel_scores[mid]["bm25"] = round(sc / max(1e-6, max_bm), 4)

        # 3. Entity-Based Retrieval
        q_entities = [e["name"] for e in self._ner.extract(query)]
        q_ent_lower = {e.lower() for e in q_entities}
        if q_ent_lower:
            ent_hits: list[tuple[str, float]] = []
            for mid, mem in eligible.items():
                m_ents = {e.lower() for e in mem.related_entities}
                overlap = len(q_ent_lower & m_ents)
                if overlap > 0:
                    ent_hits.append((mid, overlap / len(q_ent_lower)))
            ent_hits.sort(key=lambda x: x[1], reverse=True)
            for rank, (mid, sc) in enumerate(ent_hits[:15], start=1):
                channel_ranks[mid]["entity"] = rank
                channel_scores[mid]["entity"] = round(sc, 4)

        # 4. Knowledge Graph Traversal
        kg_rels, kg_mem_ids = self._kg.query_subgraph(
            user_id=user_id,
            query_entities=q_entities + q_tokens,
            include_historical=include_historical,
            max_hops=2,
        )
        graph_facts: list[str] = []
        for rel in kg_rels:
            tag = "current" if rel.is_current else "historical"
            if rel.source_memory_id in eligible and (include_historical or rel.is_current):
                graph_facts.append(f"[{tag}] {rel.fact_text}")
        for rank, mid in enumerate([m for m in kg_mem_ids if m in eligible][:15], start=1):
            channel_ranks[mid]["graph"] = rank
            channel_scores[mid]["graph"] = 1.0

        # 5. Temporal Retrieval
        is_hist_query = include_historical or any(w in query.lower() for w in ("previously", "former", "yesterday", "used to", "last "))
        temp_hits: list[tuple[str, float]] = []
        for mid, mem in eligible.items():
            if is_hist_query and (mem.status == MemoryStatus.SUPERSEDED or mem.valid_to is not None or mem.memory_type.value == "episodic"):
                temp_hits.append((mid, 0.9))
            elif not is_hist_query and mem.valid_to is None:
                fresh = self._lifecycle.compute_freshness(mem, now)
                if fresh > 0.65:
                    temp_hits.append((mid, fresh))
        temp_hits.sort(key=lambda x: x[1], reverse=True)
        for rank, (mid, sc) in enumerate(temp_hits[:12], start=1):
            channel_ranks[mid]["temporal"] = rank
            channel_scores[mid]["temporal"] = round(sc, 4)

        # 6. Hierarchical Retrieval (L4 summaries + Episode summaries)
        hier_hits = [
            (mid, 0.9 if mem.storage_tier == StorageTier.L4 else 0.7)
            for mid, mem in eligible.items()
            if mem.storage_tier == StorageTier.L4
        ]
        for rank, (mid, sc) in enumerate(hier_hits[:10], start=1):
            channel_ranks[mid]["hierarchical"] = rank
            channel_scores[mid]["hierarchical"] = sc

        episode_summaries: list[str] = []
        if episodes:
            for ep in episodes:
                if any(tok in ep.summary.lower() or tok in ep.topic.lower() for tok in q_tokens):
                    episode_summaries.append(f"[{ep.topic}] {ep.title}: {ep.summary}")

        # Reciprocal Rank Fusion (RRF, k=60) + DNA-aware context reranking
        rrf_k = 60.0
        pred_set = set(predictive_boost_ids or [])
        refl_kw = {k.lower() for k in (reflection_boost_keywords or [])}

        if predicate:
            for mid in eligible:
                channel_ranks[mid]["predicate"] = 1
                channel_scores[mid]["predicate"] = 1.0
        scored_items: list[RetrievedMemoryItem] = []
        for mid, ranks in channel_ranks.items():
            mem = eligible[mid]
            if not predicate and not (content_tokens(query) & content_tokens(mem.content)) and channel_scores[mid].get("semantic", 0) < (0.40 if self._embedder.active_backend == "sentence_transformers" else 0.55):
                continue
            # Must have at least one content-bearing channel hit (semantic, bm25, entity, or graph)
            if not any(ch in ranks for ch in ("semantic", "bm25", "entity", "graph", "predicate")):
                continue

            rrf = sum(1.0 / (rrf_k + r) for r in ranks.values())
            freshness = self._lifecycle.compute_freshness(mem, now)
            dna_factor = (
                0.38 * mem.importance_score
                + 0.34 * mem.confidence_score
                + 0.28 * freshness
            )
            rerank = (rrf * 12.0) * 0.68 + dna_factor * 0.32
            if mid in pred_set:
                rerank += 0.06
            if refl_kw and any(rk in mem.content.lower() for rk in refl_kw):
                rerank += 0.08
            if mem.pinned:
                rerank += 0.05

            scored_items.append(
                RetrievedMemoryItem(
                    memory_id=mem.memory_id,
                    content=mem.content,
                    memory_type=mem.memory_type,
                    storage_tier=mem.storage_tier,
                    category=mem.category,
                    importance_score=mem.importance_score,
                    confidence_score=mem.confidence_score,
                    freshness_score=freshness,
                    rrf_score=round(rrf, 5),
                    rerank_score=round(rerank, 5),
                    channels=sorted(ranks.keys()),
                    channel_scores=channel_scores[mid],
                    source_references=mem.source_references,
                    valid_from=mem.valid_from,
                    valid_to=mem.valid_to,
                    pinned=mem.pinned,
                )
            )

        scored_items.sort(key=lambda x: x.rerank_score, reverse=True)

        # Deduplicate content and enforce configurable token budget
        final_items: list[RetrievedMemoryItem] = []
        seen_contents: set[str] = set()
        tokens_used = 0
        for item in scored_items:
            norm_text = item.content.strip().lower()
            if norm_text in seen_contents:
                continue
            item_tokens = _estimate_tokens(item.content)
            if tokens_used + item_tokens > token_budget:
                continue
            seen_contents.add(norm_text)
            tokens_used += item_tokens
            final_items.append(item)
            if len(final_items) >= top_k:
                break

        final_ids = {it.memory_id for it in final_items}
        graph_facts = [f"[{'current' if rel.is_current else 'historical'}] {rel.fact_text}"
                       for rel in kg_rels if rel.source_memory_id in final_ids]
        return final_items, graph_facts[:8], [], tokens_used

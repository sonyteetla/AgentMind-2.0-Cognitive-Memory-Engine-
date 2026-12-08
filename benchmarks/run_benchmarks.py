"""Reproducible 4-way evaluation benchmark harness comparing memory architectures."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from backend.api.deps import AgentMindContainer
from backend.config import Settings
from backend.schemas.cognitive import FeedbackRequest
from backend.schemas.health import BenchmarkComparison, BenchmarkReport
from backend.schemas.memory import MemoryCreateRequest, MemoryType, RetentionPolicy, StorageTier, new_id
from backend.schemas.query import ChatRequest

# Reproducible multi-session benchmark corpus & ground-truth evaluation queries
_SEED_MEMORIES = [
    ("fact_role_old", "I am working as a customer support executive at Acme Corp.", MemoryType.SEMANTIC, StorageTier.L3),
    ("fact_role_new", "Actually I switched and I am working as an AI engineer at TechNova.", MemoryType.SEMANTIC, StorageTier.L3),
    ("fact_stack", "AgentMind uses MongoDB for persistent document storage and FAISS for vector search.", MemoryType.SEMANTIC, StorageTier.L3),
    ("fact_pref", "I prefer concise Python functions and type hints.", MemoryType.PROFILE, StorageTier.L3),
    ("fact_goal", "My goal is to build a temporal knowledge graph for AgentMind.", MemoryType.PROFILE, StorageTier.L3),
    ("ep_deploy", "Yesterday's deployment failed due to missing MONGODB_URI environment variable (ERR-4091).", MemoryType.EPISODIC, StorageTier.L2),
    ("proc_deploy", "Procedure before deployment: verify MONGODB_URI and run pytest suite.", MemoryType.PROCEDURAL, StorageTier.L3),
    ("ep_java", "I completed my Java microservice migration last week.", MemoryType.EPISODIC, StorageTier.L2),
]

_EVAL_CASES = [
    {
        "id": "case_current_role",
        "query": "What is my current role?",
        "expected_substrings": ["AI engineer", "TechNova"],
        "forbidden_substrings": ["customer support executive"],
    },
    {
        "id": "case_historical_role",
        "query": "What role did I previously work in?",
        "expected_substrings": ["customer support executive"],
        "forbidden_substrings": [],
        "include_historical": True,
    },
    {
        "id": "case_exact_error_code",
        "query": "Why did ERR-4091 happen during deployment?",
        "expected_substrings": ["MONGODB_URI", "ERR-4091"],
        "forbidden_substrings": [],
    },
    {
        "id": "case_preferences",
        "query": "How should Python code be styled for me?",
        "expected_substrings": ["concise Python functions"],
        "forbidden_substrings": [],
    },
    {
        "id": "case_procedure",
        "query": "What checklist should I follow before deployment?",
        "expected_substrings": ["verify MONGODB_URI", "pytest"],
        "forbidden_substrings": [],
    },
    {
        "id": "case_project_stack",
        "query": "What storage engine does AgentMind use?",
        "expected_substrings": ["MongoDB", "FAISS"],
        "forbidden_substrings": [],
    },
]


def _score_case(retrieved_texts: list[str], answer: str, case: dict) -> tuple[float, float, float]:
    """Compute (precision, recall_at_5, grounding) from actual retrieved/generated outputs."""
    expected = [s.lower() for s in case["expected_substrings"]]
    forbidden = [s.lower() for s in case.get("forbidden_substrings", [])]
    top5 = [t.lower() for t in retrieved_texts[:5]]

    # Recall@5: fraction of expected facts present in top-5 retrieved memories
    hits_in_top5 = sum(1 for exp in expected if any(exp in mem for mem in top5))
    recall_at_5 = hits_in_top5 / len(expected) if expected else 0.0

    # Retrieval Precision: fraction of top-5 items that match at least one expected fact without forbidden stale leaks
    if not top5:
        precision = 0.0
    else:
        relevant_docs = sum(
            1
            for mem in top5
            if any(exp in mem for exp in expected) and not any(fb in mem for fb in forbidden)
        )
        precision = relevant_docs / len(top5)

    # Answer Grounding: expected facts reflected in generated answer, penalized if stale forbidden facts leak
    ans_low = answer.lower()
    ans_hits = sum(1 for exp in expected if exp in ans_low)
    stale_leaks = sum(1 for fb in forbidden if fb in ans_low)
    raw_g = (ans_hits / len(expected)) if expected else 0.0
    grounding = max(0.0, raw_g - 0.5 * stale_leaks)
    return precision, recall_at_5, grounding


def run_full_benchmark(save_to_dir: Path | None = None) -> BenchmarkReport:
    """Execute reproducible evaluation across all 4 memory architecture baselines."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = Settings(
            data_dir=Path(tmpdir),
            storage_mode="local",
            embedding_backend="hashing",
            llm_provider="local_rule",
        )
        container = AgentMindContainer(cfg)
        user_id = "bench_user"

        # Seed cognitive memories & simulate role update + reflection
        for key, text, mtype, tier in _SEED_MEMORIES:
            from backend.engine.extractor import compute_confidence_score, compute_importance_score, extract_keywords
            from backend.schemas.memory import MemoryDNA

            cand = MemoryDNA(
                user_id=user_id,
                session_id="bench_s1",
                content=text,
                memory_type=mtype,
                category=key,
                storage_tier=tier,
                retention_policy=RetentionPolicy.REINFORCED,
                importance_score=compute_importance_score(text, mtype),
                confidence_score=compute_confidence_score("explicit_user"),
                keywords=extract_keywords(text),
                related_entities=[e["name"] for e in container.ner.extract(text)],
                embedding=container.embedder.embed(text),
                embedding_model_version=container.embedder.model_version,
            )
            container.lifecycle.ingest_candidate(cand, force_supersede_similar=(key == "fact_role_new"))

        per_case_summary: list[dict] = []

        # Baseline 1: LLM without persistent memory
        b1_p, b1_r, b1_g, b1_lat, b1_tok = [], [], [], [], []
        for case in _EVAL_CASES:
            t0 = time.perf_counter()
            ans = container.llm.generate_grounded_response(
                query=case["query"],
                resolved_query=case["query"],
                evidence=[],
                graph_facts=[],
                twin_summary="",
                lessons=[],
            )
            lat = (time.perf_counter() - t0) * 1000.0
            p, r, g = _score_case([], ans, case)
            b1_p.append(p)
            b1_r.append(r)
            b1_g.append(g)
            b1_lat.append(lat)
            b1_tok.append(0)

        # Baseline 2: Basic persistent memory (vector-only top-5, no lifecycle supersession filter / no BM25 / no KG)
        b2_p, b2_r, b2_g, b2_lat, b2_tok = [], [], [], [], []
        all_raw_texts = [t for _, t, _, _ in _SEED_MEMORIES]
        all_raw_vecs = container.embedder.embed_batch(all_raw_texts)
        for case in _EVAL_CASES:
            t0 = time.perf_counter()
            qv = container.embedder.embed(case["query"])
            scored = sorted(
                [(txt, container.embedder.cosine_similarity(qv, vec)) for txt, vec in zip(all_raw_texts, all_raw_vecs)],
                key=lambda x: x[1],
                reverse=True,
            )[:5]
            texts = [t for t, _ in scored]
            ans = " | ".join(texts[:2])
            lat = (time.perf_counter() - t0) * 1000.0
            p, r, g = _score_case(texts, ans, case)
            b2_p.append(p)
            b2_r.append(r)
            b2_g.append(g)
            b2_lat.append(lat)
            b2_tok.append(sum(len(t) // 4 for t in texts))

        # Baseline 3: Hybrid retrieval (Semantic + BM25 + RRF, without KG/Twin/Workflow)
        b3_p, b3_r, b3_g, b3_lat, b3_tok = [], [], [], [], []
        for case in _EVAL_CASES:
            t0 = time.perf_counter()
            items, _, _, tok = container.retriever.retrieve(
                user_id=user_id,
                session_id="bench_s2",
                query=case["query"],
                top_k=5,
                include_historical=bool(case.get("include_historical", False)),
            )
            texts = [it.content for it in items]
            ans = container.llm.generate_grounded_response(
                query=case["query"],
                resolved_query=case["query"],
                evidence=items,
                graph_facts=[],
                twin_summary="",
                lessons=[],
            )
            lat = (time.perf_counter() - t0) * 1000.0
            p, r, g = _score_case(texts, ans, case)
            b3_p.append(p)
            b3_r.append(r)
            b3_g.append(g)
            b3_lat.append(lat)
            b3_tok.append(tok)

        # Baseline 4: Full AgentMind Cognitive Architecture (cross-session workflow + KG + Twin + XAI)
        b4_p, b4_r, b4_g, b4_lat, b4_tok = [], [], [], [], []
        for case in _EVAL_CASES:
            resp = container.orchestrator.process_chat(
                ChatRequest(
                    user_id=user_id,
                    session_id="bench_s2",
                    message=case["query"],
                    include_historical=bool(case.get("include_historical", False)),
                )
            )
            texts = [it.content for it in resp.evidence.retrieved_items] + resp.evidence.graph_paths
            p, r, g = _score_case(texts, resp.answer, case)
            b4_p.append(p)
            b4_r.append(r)
            b4_g.append(g)
            b4_lat.append(resp.evidence.processing_time_ms)
            b4_tok.append(resp.evidence.token_budget_used)
            per_case_summary.append(
                {
                    "case_id": case["id"],
                    "query": case["query"],
                    "routing_status": resp.routing_status.value,
                    "recall_at_5": round(r, 3),
                    "grounding": round(g, 3),
                    "latency_ms": resp.evidence.processing_time_ms,
                }
            )

        def _agg(name: str, ps: list[float], rs: list[float], gs: list[float], ls: list[float], ts: list[float]) -> BenchmarkComparison:
            n = len(ps)
            return BenchmarkComparison(
                system_name=name,
                retrieval_precision=round(sum(ps) / n, 3),
                recall_at_5=round(sum(rs) / n, 3),
                answer_grounding=round(sum(gs) / n, 3),
                avg_latency_ms=round(sum(ls) / n, 2),
                avg_context_tokens=round(sum(ts) / n, 1),
                cases_evaluated=n,
            )

        report = BenchmarkReport(
            run_id=new_id("bench"),
            dataset_size=len(_EVAL_CASES),
            comparisons=[
                _agg("1. LLM Without Memory", b1_p, b1_r, b1_g, b1_lat, b1_tok),
                _agg("2. Basic Persistent Memory", b2_p, b2_r, b2_g, b2_lat, b2_tok),
                _agg("3. Hybrid Retrieval", b3_p, b3_r, b3_g, b3_lat, b3_tok),
                _agg("4. Full Cognitive Memory (AgentMind)", b4_p, b4_r, b4_g, b4_lat, b4_tok),
            ],
            notes=[
                "All measurements collected live on an isolated temporary store with deterministic hashing-384 embeddings and local_rule synthesizer.",
                "Basic Persistent Memory skips lifecycle supersession and BM25/KG channels; Full Cognitive Memory executes the 14-step workflow with Temporal KG and RRF reranking.",
            ],
            per_case_summary=per_case_summary,
        )

        if save_to_dir is not None:
            out_path = Path(save_to_dir) / "latest_benchmark.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")

        return report


if __name__ == "__main__":
    rep = run_full_benchmark(Path("data"))
    print(json.dumps(rep.model_dump(mode="json"), indent=2))

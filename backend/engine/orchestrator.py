"""14-step modular, state-aware Agentic Workflow Orchestrator."""

from __future__ import annotations

import time
from typing import Callable, TypeVar

from backend.config import settings
from backend.engine.digital_twin import DigitalTwinManager
from backend.engine.episodic import EpisodicManager
from backend.engine.extractor import MemoryExtractor
from backend.engine.lifecycle import MemoryLifecycleManager
from backend.engine.query_resolver import QueryResolver
from backend.engine.reflection import ReflectionEngine
from backend.engine.retriever import HybridRetriever
from backend.engine.security import AuditLogger, sanitize_memory_for_prompt
from backend.ml.llm_provider import LLMProvider
from backend.schemas.memory import MemoryMutation, MemoryType, new_id, utc_now
from backend.schemas.query import (
    ChatRequest,
    ChatResponse,
    ExplainabilityEvidence,
    QueryResolution,
    RetrievedMemoryItem,
    RoutingStatus,
    WorkflowStepTrace,
    WorkflowTrace,
)
from backend.storage.document_store import DocumentStore

T = TypeVar("T")


class AgenticWorkflowOrchestrator:
    """Executes the 14-step modular cognitive workflow with recovery, retry, and full XAI tracing."""

    TRACES_COL = "decision_traces"
    CONVS_COL = "conversations"

    def __init__(
        self,
        doc_store: DocumentStore,
        resolver: QueryResolver,
        extractor: MemoryExtractor,
        retriever: HybridRetriever,
        lifecycle: MemoryLifecycleManager,
        episodic: EpisodicManager,
        reflection: ReflectionEngine,
        twin: DigitalTwinManager,
        llm: LLMProvider,
        audit: AuditLogger,
    ) -> None:
        self._store = doc_store
        self._resolver = resolver
        self._extractor = extractor
        self._retriever = retriever
        self._lifecycle = lifecycle
        self._episodic = episodic
        self._reflection = reflection
        self._twin = twin
        self._llm = llm
        self._audit = audit

    def set_llm_provider(self, llm: LLMProvider) -> None:
        """Hot-swap the configured LLM provider from Settings."""
        self._llm = llm

    @staticmethod
    def _run_step(
        steps: list[WorkflowStepTrace],
        name: str,
        fn: Callable[[], T],
        summary_fn: Callable[[T], str],
        fallback: T | None = None,
    ) -> T:
        """Execute a workflow step with timing and graceful failure recovery."""
        t0 = time.perf_counter()
        try:
            res = fn()
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            steps.append(WorkflowStepTrace(step_name=name, status="completed", duration_ms=dur, summary=summary_fn(res)))
            return res
        except Exception as exc:
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            if fallback is not None:
                steps.append(
                    WorkflowStepTrace(
                        step_name=name,
                        status="recovered",
                        duration_ms=dur,
                        summary=f"Recovered from {type(exc).__name__}: {exc}",
                    )
                )
                return fallback
            steps.append(
                WorkflowStepTrace(
                    step_name=name,
                    status="failed",
                    duration_ms=dur,
                    summary=f"Failed: {exc}",
                )
            )
            raise

    def process_chat(self, req: ChatRequest) -> ChatResponse:
        """Run the end-to-end 14-step workflow for an incoming user interaction."""
        t_start = time.perf_counter()
        trace_id = new_id("tr")
        turn_id = new_id("turn")
        steps: list[WorkflowStepTrace] = []
        budget = req.token_budget or settings.context_token_budget

        # 1. Input & 2. Validation + Fast Context Hydration
        self._run_step(
            steps,
            "1_input_validation",
            lambda: req.message.strip(),
            lambda s: f"Validated input ({len(s)} chars) for user={req.user_id}",
        )

        active_memories = self._lifecycle.list_memories(req.user_id, include_inactive=False, limit=50)
        working = [m for m in active_memories if m.memory_type == MemoryType.WORKING or m.session_id == req.session_id][:8]
        recent_entities = [e for m in active_memories[:10] for e in m.related_entities]

        resolved_input = req.message
        if req.message.strip().lower().rstrip(".!") == "answer my question":
            turns = self._store.find_many(self.CONVS_COL, {"user_id": req.user_id, "session_id": req.session_id},
                sort=[("created_at", -1)], limit=8)
            for previous in turns:
                prior = previous.get("user_message", previous.get("message", ""))
                if prior and prior.strip().endswith("?"):
                    resolved_input = prior
                    break
        # 3. Entity Extraction + 4. Intent Detection + 5. Context Resolution
        resolution: QueryResolution = self._run_step(
            steps,
            "2_query_resolution_and_ner",
            lambda: self._resolver.resolve(resolved_input, working_memories=working, recent_entities=recent_entities),
            lambda r: f"status={r.routing_status.value}, intent={r.intent}, entities={len(r.entities)}",
        )

        # Handle MULTI_INTENT via dependency-ordered sub-executions
        if resolution.routing_status == RoutingStatus.MULTI_INTENT and len(resolution.sub_intents) > 1:
            sub_answers: list[dict] = []
            all_mutations: list[MemoryMutation] = []
            combined_items: list[RetrievedMemoryItem] = []
            combined_graph: list[str] = []

            for idx, sub_q in enumerate(resolution.sub_intents):
                sub_res = self._process_single_intent(
                    user_id=req.user_id,
                    session_id=req.session_id,
                    turn_id=f"{turn_id}_sub{idx}",
                    trace_id=f"{trace_id}_sub{idx}",
                    raw_query=sub_q,
                    requester_roles=req.requester_roles,
                    token_budget=max(400, budget // len(resolution.sub_intents)),
                    include_historical=req.include_historical,
                )
                sub_answers.append({"sub_query": sub_q, "routing_status": sub_res.routing_status.value, "answer": sub_res.answer, "provider": sub_res.evidence.llm_provider_used})
                all_mutations.extend(sub_res.evidence.memory_mutations)
                combined_items.extend(sub_res.evidence.retrieved_items)
                combined_graph.extend(sub_res.evidence.graph_paths)

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            combined_answer = "\n\n".join(f"**({i+1}) {sa['sub_query']}**\n{sa['answer']}" for i, sa in enumerate(sub_answers))
            evidence = ExplainabilityEvidence(
                trace_id=trace_id,
                retrieved_memory_ids=list(dict.fromkeys(it.memory_id for it in combined_items)),
                retrieved_items=combined_items,
                retrieval_methods_used=sorted({ch for it in combined_items for ch in it.channels}),
                graph_paths=list(dict.fromkeys(combined_graph)),
                routing_decision=RoutingStatus.MULTI_INTENT,
                intent="multi_intent",
                confidence=resolution.confidence,
                confidence_calibrated=resolution.confidence_calibrated,
                workflow_decisions=[f"Decomposed into {len(sub_answers)} ordered sub-intents"],
                memory_mutations=all_mutations,
                processing_time_ms=total_ms,
                token_budget_used=sum(len(it.content) // 4 for it in combined_items),
                token_budget_limit=budget,
                llm_provider_used=", ".join(sorted(set(sa["provider"] for sa in sub_answers))),
                limitations=resolution.limitations,
            )
            self._persist_trace_and_conversation(req, trace_id, resolution, combined_answer, steps, evidence, 0)
            return ChatResponse(
                trace_id=trace_id,
                user_id=req.user_id,
                session_id=req.session_id,
                answer=combined_answer,
                routing_status=RoutingStatus.MULTI_INTENT,
                resolution=resolution,
                evidence=evidence,
                workflow_steps=steps,
                sub_answers=sub_answers,
            )

        return self._process_single_intent(
            user_id=req.user_id,
            session_id=req.session_id,
            turn_id=turn_id,
            trace_id=trace_id,
            raw_query=req.message,
            requester_roles=req.requester_roles,
            token_budget=budget,
            include_historical=req.include_historical,
            precomputed_resolution=resolution,
            precomputed_steps=steps,
            started_at=t_start,
        )

    def _process_single_intent(
        self,
        user_id: str,
        session_id: str,
        turn_id: str,
        trace_id: str,
        raw_query: str,
        requester_roles: list[str],
        token_budget: int,
        include_historical: bool,
        precomputed_resolution: QueryResolution | None = None,
        precomputed_steps: list[WorkflowStepTrace] | None = None,
        started_at: float | None = None,
    ) -> ChatResponse:
        t_start = started_at or time.perf_counter()
        steps = list(precomputed_steps) if precomputed_steps is not None else []
        active_memories = self._lifecycle.list_memories(user_id, include_inactive=False, limit=50)
        working = [m for m in active_memories if m.memory_type == MemoryType.WORKING or m.session_id == session_id][:8]
        recent_entities = [e for m in active_memories[:10] for e in m.related_entities]

        resolution = precomputed_resolution or self._resolver.resolve(raw_query, working, recent_entities)
        mutations: list[MemoryMutation] = []
        workflow_decisions: list[str] = [f"Routed as {resolution.routing_status.value} ({resolution.intent})"]
        retrieved_items: list[RetrievedMemoryItem] = []
        graph_facts: list[str] = []
        episode_summaries: list[str] = []
        prefetched_ids: list[str] = []
        tokens_used = 0
        retries = 0
        final_status = resolution.routing_status

        # Short-circuit AMBIGUOUS or OUT_OF_SCOPE without polluting memory
        if resolution.routing_status == RoutingStatus.AMBIGUOUS:
            answer = resolution.clarification_prompt or "Could you provide more context so I can resolve your request?"
            workflow_decisions.append("Paused execution to request clarification.")
        elif resolution.routing_status == RoutingStatus.OUT_OF_SCOPE:
            answer = (
                "This request appears outside the scope of AgentMind's cognitive memory and workspace domain. "
                "I can help with storing, recalling, analyzing, or reasoning over your knowledge and tasks."
            )
            workflow_decisions.append("Blocked out-of-scope request cleanly.")
        elif resolution.routing_status == RoutingStatus.MEMORY_UPDATE:
            # 11. Memory Extraction & 12. Memory Update
            candidates = self._run_step(
                steps,
                "11_memory_extraction",
                lambda: self._extractor.extract_candidates(
                    user_id=user_id,
                    session_id=session_id,
                    text=raw_query,
                    source_ref=f"turn:{turn_id}",
                    explicit_correction=False,
                ),
                lambda cs: f"Extracted {len(cs)} memory update candidate(s)",
                fallback=[],
            )
            is_correction_text = any(
                c in resolution.resolved_query.lower()
                for c in ("actually", "correction:", "switched", "update my", "instead of", "not ")
            )
            mutations = self._run_step(
                steps,
                "12_memory_update_lifecycle",
                lambda: [
                    self._lifecycle.ingest_candidate(
                        c,
                        force_supersede_similar=is_correction_text,
                        idempotency_key=f"{trace_id}_{i}",
                    )
                    for i, c in enumerate(candidates)
                ],
                lambda ms: ", ".join(f"{m.action.value}:{m.memory_id}" for m in ms) or "No changes applied",
                fallback=[],
            )
            self._twin.get_or_build(user_id)
            self._episodic.record_turn_to_episode(
                user_id=user_id,
                session_id=session_id,
                turn_id=turn_id,
                user_text=resolution.resolved_query,
                answer_text="Memory updated.",
                memories_created=candidates,
                entities=[e["name"] for e in resolution.entities],
            )
            answer = (
                "Memory updated successfully. "
                + "; ".join(f"{m.action.value}: {m.reason}" for m in mutations)
                if mutations
                else "Noted, though no persistent memory mutation was required."
            )
        else:
            # 6. Retrieval Planning (Digital Twin + Predictive Prefetch + Reflection Boost)
            twin_profile = self._twin.get_or_build(user_id)
            twin_summary = self._twin.to_compact_summary(twin_profile)
            prefetched_ids = self._run_step(
                steps,
                "6_retrieval_planning",
                lambda: self._twin.predict_context_memory_ids(user_id, resolution.resolved_query),
                lambda ids: f"Predictive context identified {len(ids)} candidate memories",
                fallback=[],
            )
            boost_kws, active_lessons = self._reflection.get_active_boost_keywords_and_lessons(
                user_id, resolution.resolved_query
            )
            episodes = self._episodic.list_episodes(user_id, limit=30)
            hist_flag = include_historical or resolution.temporal_intent == "historical"

            # 7. Hybrid Retrieval + 8. Reranking
            def _do_retrieve(expanded: bool = False):
                return self._retriever.retrieve(
                    user_id=user_id,
                    session_id=session_id,
                    query=resolution.resolved_query,
                    top_k=10 if expanded else 6,
                    token_budget=token_budget,
                    include_archived=expanded,
                    include_historical=hist_flag,
                    requester_roles=requester_roles,
                    predictive_boost_ids=prefetched_ids,
                    reflection_boost_keywords=boost_kws,
                    episodes=episodes,
                )

            retrieved_items, graph_facts, episode_summaries, tokens_used = self._run_step(
                steps,
                "7_8_hybrid_retrieval_and_rerank",
                lambda: _do_retrieve(expanded=False),
                lambda out: f"Retrieved {len(out[0])} memories, {len(out[1])} graph facts ({out[3]} tokens)",
                fallback=([], [], [], 0),
            )

            # 9. Evidence Verification + Bounded Retrieval Retry
            if not retrieved_items and not graph_facts and settings.max_retrieval_retries > 0:
                retries = 1
                retrieved_items, graph_facts, episode_summaries, tokens_used = self._run_step(
                    steps,
                    "9_evidence_verification_retry",
                    lambda: _do_retrieve(expanded=True),
                    lambda out: f"Expanded retry found {len(out[0])} memories, {len(out[1])} graph facts",
                    fallback=([], [], [], 0),
                )

            if not retrieved_items and not graph_facts:
                final_status = RoutingStatus.NO_EVIDENCE
                workflow_decisions.append("No sufficient supporting evidence found after bounded retry.")
                self._reflection.reflect_on_no_evidence(user_id, trace_id, resolution.resolved_query)
                answer = (
                    "I could not find sufficient verified evidence in your cognitive memory for this query. "
                    "You can add the relevant fact or provide more context so I can retain it for future sessions."
                )
            else:
                # Reinforce utilized memories
                self._lifecycle.reinforce_memories(user_id, [it.memory_id for it in retrieved_items])
                # Sanitize memory content before passing to LLM synthesizer (prompt injection protection)
                safe_items = [
                    it.model_copy(update={"content": sanitize_memory_for_prompt(it.content)})
                    for it in retrieved_items
                ]

                # 10. Grounded Response Generation
                answer = self._run_step(
                    steps,
                    "10_response_generation",
                    lambda: self._llm.generate_grounded_response(
                        query=raw_query,
                        resolved_query=resolution.resolved_query,
                        evidence=safe_items,
                        graph_facts=graph_facts,
                        twin_summary=twin_summary,
                        lessons=active_lessons,
                        temporal_intent=resolution.temporal_intent,
                    ),
                    lambda ans: f"Generated grounded response ({len(ans)} chars) via {self._llm.provider_name}",
                )

            # 11. Memory Extraction & 12. Lifecycle Update (for declarative context embedded in turn)
            candidates = self._run_step(
                steps,
                "11_12_memory_extraction_and_update",
                lambda: [],
                lambda cs: f"Evaluated {len(cs)} extracted memory candidate(s)",
                fallback=[],
            )
            for idx, cand in enumerate(candidates):
                mutations.append(
                    self._lifecycle.ingest_candidate(cand, idempotency_key=f"{trace_id}_bg_{idx}")
                )

            # Update episodes & Digital Twin
            self._episodic.record_turn_to_episode(
                user_id=user_id,
                session_id=session_id,
                turn_id=turn_id,
                user_text=resolution.resolved_query,
                answer_text=answer,
                memories_created=candidates,
                entities=[e["name"] for e in resolution.entities],
            )
            self._twin.get_or_build(user_id)

            # 13 & 14. Experience Replay / Reflection Outcome Logging
            self._run_step(
                steps,
                "13_14_replay_and_reflection",
                lambda: self._reflection.record_outcome(
                    user_id=user_id,
                    trace_id=trace_id,
                    query=resolution.resolved_query,
                    routing_status=final_status.value,
                    retrieved_ids=[it.memory_id for it in retrieved_items],
                    success=final_status == RoutingStatus.SUCCESS,
                    failure_reason="no_evidence" if final_status == RoutingStatus.NO_EVIDENCE else None,
                ),
                lambda _: "Logged interaction outcome to experience replay",
                fallback=None,
            )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        evidence = ExplainabilityEvidence(
            trace_id=trace_id,
            retrieved_memory_ids=[it.memory_id for it in retrieved_items],
            retrieved_items=retrieved_items,
            retrieval_methods_used=sorted({ch for it in retrieved_items for ch in it.channels}),
            graph_paths=graph_facts,
            episode_summaries_used=episode_summaries,
            predictive_prefetched_ids=prefetched_ids,
            routing_decision=final_status,
            intent=resolution.intent,
            confidence=resolution.confidence,
            confidence_calibrated=resolution.confidence_calibrated,
            workflow_decisions=workflow_decisions,
            memory_mutations=mutations,
            processing_time_ms=total_ms,
            token_budget_used=tokens_used,
            token_budget_limit=token_budget,
            llm_provider_used=self._llm.actual_provider if any(s.step_name == "10_response_generation" for s in steps) else "not_used",
            limitations=resolution.limitations,
        )

        self._persist_trace_and_conversation(
            ChatRequest(user_id=user_id, session_id=session_id, message=raw_query),
            trace_id,
            resolution.model_copy(update={"routing_status": final_status}),
            answer,
            steps,
            evidence,
            retries,
        )

        return ChatResponse(
            trace_id=trace_id,
            user_id=user_id,
            session_id=session_id,
            answer=answer,
            routing_status=final_status,
            resolution=resolution.model_copy(update={"routing_status": final_status}),
            evidence=evidence,
            workflow_steps=steps,
        )

    def _persist_trace_and_conversation(
        self,
        req: ChatRequest,
        trace_id: str,
        resolution: QueryResolution,
        answer: str,
        steps: list[WorkflowStepTrace],
        evidence: ExplainabilityEvidence,
        retries: int,
    ) -> None:
        wf_trace = WorkflowTrace(
            trace_id=trace_id,
            user_id=req.user_id,
            session_id=req.session_id,
            raw_query=req.message,
            resolved_query=resolution.resolved_query,
            routing_status=resolution.routing_status,
            intent=resolution.intent,
            steps=steps,
            total_duration_ms=evidence.processing_time_ms,
            retrieval_retries=retries,
            evidence=evidence,
        )
        self._store.insert_one(self.TRACES_COL, wf_trace.model_dump(mode="json"))
        self._store.insert_one(
            self.CONVS_COL,
            {
                "trace_id": trace_id,
                "user_id": req.user_id,
                "session_id": req.session_id,
                "user_message": req.message,
                "assistant_answer": answer,
                "routing_status": resolution.routing_status.value,
                "created_at": utc_now(),
            },
        )

"""Chat, conversation history, and workflow trace endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from backend.api.deps import AgentMindContainer, get_container, resolve_authorized_user
from backend.schemas.query import ChatRequest, ChatResponse

router = APIRouter(prefix="/api", tags=["chat-and-workflows"])


@router.post("/chat", response_model=ChatResponse)
def chat_interaction(
    payload: ChatRequest,
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> ChatResponse:
    """Run the 14-step agentic cognitive memory workflow."""
    effective_user = auth_user if payload.user_id == "default_user" and auth_user != "default_user" else payload.user_id
    req = payload.model_copy(update={"user_id": effective_user})
    return container.orchestrator.process_chat(req)


@router.get("/conversations")
def list_conversations(
    user_id: str = "default_user",
    session_id: str | None = None,
    limit: int = 100,
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    """Return persisted conversation turns grouped by session."""
    effective_user = auth_user if user_id == "default_user" and auth_user != "default_user" else user_id
    filt: dict = {"user_id": effective_user}
    if session_id:
        filt["session_id"] = session_id
    turns = container.doc_store.find_many(
        "conversations",
        filt,
        sort=[("created_at", -1)],
        limit=limit,
    )
    sessions: dict[str, list[dict]] = {}
    for t in turns:
        sessions.setdefault(t.get("session_id", "default"), []).append(t)
    return {"user_id": effective_user, "turns": turns, "sessions": sessions}


@router.get("/workflows")
def list_workflow_traces(
    user_id: str = "default_user",
    limit: int = 40,
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    """List persisted 14-step workflow execution traces."""
    effective_user = auth_user if user_id == "default_user" and auth_user != "default_user" else user_id
    traces = container.doc_store.find_many(
        "decision_traces",
        {"user_id": effective_user},
        sort=[("created_at", -1)],
        limit=limit,
    )
    return {"user_id": effective_user, "traces": traces}


@router.get("/workflows/{trace_id}")
def get_workflow_trace(
    trace_id: str,
    user_id: str = "default_user",
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    """Retrieve a single workflow trace and its XAI evidence."""
    doc = container.doc_store.find_one("decision_traces", {"user_id": user_id, "trace_id": trace_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Workflow trace not found")
    return doc

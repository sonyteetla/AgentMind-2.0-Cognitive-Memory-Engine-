"""Episodic hierarchy, Digital Twin, Reflection Engine, and Feedback endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.api.deps import AgentMindContainer, get_container, resolve_authorized_user
from backend.schemas.cognitive import FeedbackRequest

router = APIRouter(prefix="/api", tags=["cognitive-modules"])


class TwinPatchRequest(BaseModel):
    display_name: str | None = None
    custom_notes: str | None = None


@router.get("/episodes")
def list_episodes(
    user_id: str = "default_user",
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    effective_user = auth_user if user_id == "default_user" and auth_user != "default_user" else user_id
    return {
        "episodes": [e.model_dump(mode="json") for e in container.episodic.list_episodes(effective_user)],
        "topics": [t.model_dump(mode="json") for t in container.episodic.get_topic_hierarchy(effective_user)],
    }


@router.get("/twin")
def get_digital_twin(
    user_id: str = "default_user",
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    effective_user = auth_user if user_id == "default_user" and auth_user != "default_user" else user_id
    return container.twin.get_or_build(effective_user).model_dump(mode="json")


@router.patch("/twin")
def update_digital_twin(
    payload: TwinPatchRequest,
    user_id: str = "default_user",
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    twin = container.twin.update_manual_fields(
        user_id=user_id,
        display_name=payload.display_name,
        custom_notes=payload.custom_notes,
    )
    return twin.model_dump(mode="json")


@router.get("/reflection")
def list_reflection_history(
    user_id: str = "default_user",
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    effective_user = auth_user if user_id == "default_user" and auth_user != "default_user" else user_id
    return {
        "lessons": [l.model_dump(mode="json") for l in container.reflection.list_lessons(effective_user)],
        "replay_history": container.reflection.list_replay_history(effective_user),
    }


@router.post("/feedback")
def submit_feedback(
    payload: FeedbackRequest,
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    res = container.reflection.process_feedback(payload)
    container.twin.get_or_build(payload.user_id)
    return res


@router.post("/reflection/lessons/{lesson_id}/validate")
def validate_lesson(
    lesson_id: str,
    approve: bool = True,
    user_id: str = "default_user",
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    les = container.reflection.validate_lesson(user_id, lesson_id, approve=approve)
    if not les:
        raise HTTPException(status_code=404, detail="Lesson not found")
    return les.model_dump(mode="json")

"""Independent regression scenarios for observed failures."""
import pytest
from backend.schemas.query import ChatRequest, RoutingStatus
from backend.schemas.memory import MemoryStatus
from backend.config import Settings
from backend.api.deps import AgentMindContainer

def chat(c, text, user="review", session="one"):
    return c.orchestrator.process_chat(ChatRequest(user_id=user, session_id=session, message=text))

@pytest.mark.parametrize("query", [
    "Who is my current employer?", "Which company do I work for?",
    "where am i currently employed", "Where do I work?", "What is my employer?",
    "Which hospital do I work at?", "who is my employer", "Where do I work now?",
])
def test_employer_paraphrases(isolated_container, query):
    c = isolated_container
    chat(c, "I completed my Java project yesterday.")
    chat(c, "Hello, my name is Mira & I work at Cedar Hospital.")
    r = chat(c, query)
    assert r.routing_status == RoutingStatus.SUCCESS
    assert "Cedar Hospital" in r.answer
    assert len(r.evidence.retrieved_items) == 1
    assert all("Java" not in x.content for x in r.evidence.retrieved_items)

@pytest.mark.parametrize("instruction", ["Fix it", "answer my question", "update memory", "Help", "Check it", "Do that", "Tell me", "Thanks"])
def test_no_command_pollution(isolated_container, instruction):
    c = isolated_container
    chat(c, "My name is Mira.")
    n = len(c.lifecycle.list_memories("review"))
    chat(c, instruction)
    assert len(c.lifecycle.list_memories("review")) == n

@pytest.mark.parametrize("query", ["What is my Employee ID?", "Where do I work?", "What is my name?", "Where do I live?", "What is my current role?"])
def test_missing_fact_abstention(isolated_container, query):
    c = isolated_container
    chat(c, "I completed my Java project yesterday.")
    r = chat(c, query)
    assert r.routing_status == RoutingStatus.NO_EVIDENCE
    assert not r.evidence.retrieved_items
    assert not r.evidence.graph_paths

def test_atomic_temporal_duplicate_multi_intent_and_restart(isolated_container):
    c = isolated_container
    chat(c, "Hey, I am Mira & I work in Cedar Hospital.")
    assert len(c.lifecycle.list_memories("review")) == 2
    r = chat(c, "Actually, I now work at Atlas Systems.")
    assert r.evidence.memory_mutations[0].action.value == "SUPERSEDE"
    assert chat(c, "I currently work at atlas systems").evidence.memory_mutations[0].action.value == "MERGE"
    assert "Atlas Systems" in chat(c, "Who is my current employer?", session="two").answer
    old = chat(c, "Where did I work previously?")
    assert "Cedar Hospital" in old.answer and "Atlas" not in old.answer
    r = chat(c, "Where do I work and what is my name?")
    assert r.routing_status == RoutingStatus.MULTI_INTENT
    assert all(x in r.answer for x in ("Mira", "Atlas Systems"))
    assert not any("Cedar" in x.content for x in r.evidence.retrieved_items)
    new = AgentMindContainer(Settings(data_dir=c.settings.data_dir, storage_mode="local", embedding_backend="hashing"))
    assert "Atlas Systems" in chat(new, "Where do I work?", session="three").answer
    assert chat(new, "Where do I work?", user="another").routing_status == RoutingStatus.NO_EVIDENCE
    graph = new.kg.get_full_graph("review", include_historical=True)
    employment = [e for e in graph.relations if e.predicate == "EMPLOYED_AT"]
    assert len(employment) == 2
    assert sum(e.is_current for e in employment) == 1

@pytest.mark.parametrize("text", ["Who is my employer?", "Where do I work?", "What is my name?", "What is my employee ID?"])
def test_queries_never_mutate(isolated_container, text):
    c = isolated_container
    chat(c, "My name is Mira.")
    r = chat(c, text)
    assert not r.evidence.memory_mutations
    assert len(c.lifecycle.list_memories("review")) == 1

def test_concurrent_employer_no_implicit_supersession(isolated_container):
    c = isolated_container
    chat(c, "I work at Cedar Hospital.")
    chat(c, "I work at Atlas Systems.")
    r = chat(c, "Where do I work?")
    assert "multiple active" in r.answer
    assert len(c.lifecycle.list_memories("review")) == 2

@pytest.mark.parametrize("statement", ["My name is Dana.", "Call me Dana.", "I am Dana."])
def test_name_variants(isolated_container, statement):
    c = isolated_container
    chat(c, statement)
    assert "Dana" in chat(c, "What is my name?").answer

@pytest.mark.parametrize("statement", ["I work at Flint Labs.", "My employer is Flint Labs.", "I am employed by Flint Labs."])
def test_employer_variants(isolated_container, statement):
    c = isolated_container
    chat(c, statement)
    assert "Flint Labs" in chat(c, "Who is my employer?").answer

@pytest.mark.parametrize("query", ["What was my previous employer?", "Where did I work before?", "Who was my former employer?"])
def test_empty_history(isolated_container, query):
    c = isolated_container
    chat(c, "I work at Flint Labs.")
    assert chat(c, query).routing_status == RoutingStatus.NO_EVIDENCE

@pytest.mark.parametrize("query", ["What's my name?", "What is my name?", "Who am I?"])
def test_name_questions(isolated_container, query):
    c = isolated_container
    chat(c, "My name is Dana.")
    assert "Dana" in chat(c, query).answer

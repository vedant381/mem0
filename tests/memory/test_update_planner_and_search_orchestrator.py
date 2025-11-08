import json
import os
from typing import Any, Dict, List
import pytest

# Ensure refactor path active
os.environ["MEM0_REFACTOR_ENABLE"] = "1"

# Targets
from mem0.memory.planning.update_planner import UpdatePlanner  # [`UpdatePlanner.plan()`](mem0/memory/planning/update_planner.py:73)
from mem0.memory.core.orchestration import SearchOrchestrator  # [`SearchOrchestrator.search_sync()`](mem0/memory/core/orchestration.py:446)
from mem0.memory.repository.memory_repository import MemoryRepository  # [`MemoryRepository.search()`](mem0/memory/repository/memory_repository.py:219)
from mem0.memory.processors.filter_processor import FilterProcessor  # [`FilterProcessor.process()`](mem0/memory/processors/filter_processor.py:1)
from mem0.memory.processors.metadata_builder import MetadataBuilder  # [`MetadataBuilder.build()`](mem0/memory/processors/metadata_builder.py:1)

# ---------------------------
# Stubs
# ---------------------------

class StubLLMPlanner:
    """
    Returns pre-canned JSON depending on keywords inside prompt to exercise all events.
    """
    def generate_response(self, messages, response_format=None):
        prompt = messages[0]["content"]
        # Provide all event types
        return json.dumps(
            {
                "memory": [
                    {"id": "0", "text": "Keep existing", "event": "NONE", "old_memory": "Keep existing"},
                    {"id": "1", "text": "Updated fact", "event": "UPDATE", "old_memory": "Old fact"},
                    {"id": "2", "text": "Obsolete fact", "event": "DELETE", "old_memory": "Obsolete fact"},
                    {"id": None, "text": "New fact added", "event": "ADD"},
                ]
            }
        )

class StubLLMInvalidJSON:
    def generate_response(self, messages, response_format=None):
        return "```json\n{ not: valid\n```"

class StubEmbedder:
    def embed(self, text: str, memory_action: str):
        return [len(text) % 10, (sum(ord(c) for c in text) % 17), 1.0 if memory_action != "search" else 0.0]

class StubVectorStore:
    def __init__(self):
        self._items: Dict[str, Dict[str, Any]] = {}
    def insert(self, vectors, ids, payloads):
        for vid, pl in zip(ids, payloads):
            self._items[vid] = {"id": vid, "payload": pl, "score": 0.85}
    def get(self, vector_id):
        item = self._items.get(vector_id)
        if not item:
            return None
        return type("VectorMem", (), item)
    def update(self, vector_id, vector, payload):
        if vector_id in self._items:
            self._items[vector_id]["payload"] = payload
    def delete(self, vector_id):
        if vector_id in self._items:
            del self._items[vector_id]
    def list(self, filters: Dict[str, Any], limit: int = 100):
        out = []
        for mem in self._items.values():
            if all(mem["payload"].get(k) == v for k, v in filters.items()):
                out.append(type("VectorMem", (), mem))
        return out[:limit]
    def search(self, query: str, vectors, limit: int, filters: Dict[str, Any]):
        # naive contains
        out = []
        for mem in self._items.values():
            if all(mem["payload"].get(k) == v for k, v in filters.items()):
                if query.lower() in mem["payload"].get("data", "").lower():
                    out.append(type("VectorMem", (), mem))
        return out[:limit]

# Simple reranker stub: reverse order
class StubReranker:
    def rerank(self, query: str, memories: List[Dict[str, Any]], limit: int):
        return list(reversed(memories[:limit]))

# ---------------------------
# Fixtures
# ---------------------------

@pytest.fixture
def repository():
    vs = StubVectorStore()
    emb = StubEmbedder()
    # Minimal history DB stub with add_history signature
    class HistoryDBStub:
        def add_history(self, *args, **kwargs): pass
    return MemoryRepository.maybe_create(vector_store=vs, embedder=emb, history_db=HistoryDBStub())

@pytest.fixture
def planner_stub():
    return UpdatePlanner(StubLLMPlanner())

@pytest.fixture
def metadata_builder():
    return MetadataBuilder()

@pytest.fixture
def filter_processor():
    return FilterProcessor()

# ---------------------------
# UpdatePlanner Tests
# ---------------------------

def test_update_planner_all_events(planner_stub):
    existing = [
        {"id": "0", "text": "Keep existing"},
        {"id": "1", "text": "Old fact"},
        {"id": "2", "text": "Obsolete fact"},
    ]
    new_facts = ["Keep existing", "Updated fact", "Obsolete fact", "New fact added"]
    actions = planner_stub.plan(existing, new_facts)
    events = {a["event"] for a in actions}
    assert events == {"NONE", "UPDATE", "DELETE", "ADD"}
    # Ensure ADD action has id None
    add_action = [a for a in actions if a["event"] == "ADD"][0]
    assert add_action["id"] is None

def test_update_planner_empty_facts_returns_empty(planner_stub):
    existing = [{"id": "0", "text": "Something"}]
    actions = planner_stub.plan(existing, [])
    assert actions == []

def test_update_planner_invalid_json_resilience():
    planner = UpdatePlanner(StubLLMInvalidJSON())
    actions = planner.plan([{"id": "0", "text": "X"}], ["New"])
    assert actions == []  # Malformed JSON -> empty

# ---------------------------
# SearchOrchestrator Tests
# ---------------------------

@pytest.fixture
def populated_repository(repository):
    # Add some memories via repository.create to exercise formatting
    mid1 = repository.create("Alice likes Python", {"user_id": "u-search"})
    mid2 = repository.create("Alice likes Rust", {"user_id": "u-search"})
    mid3 = repository.create("Bob likes Go", {"user_id": "u-other"})
    return repository, [mid1, mid2, mid3]

def test_search_orchestrator_basic(populated_repository, metadata_builder, filter_processor):
    repository, _ = populated_repository
    so = SearchOrchestrator(
        repository=repository,
        embedder=repository.embedder,
        reranker=None,
        filter_processor=filter_processor,
        metadata_builder=metadata_builder,
        telemetry_cb=None,
        graph_search_fn=None,
    )
    res = so.search_sync(
        "Alice",
        user_id="u-search",
        agent_id=None,
        run_id=None,
        filters=None,
        limit=10,
        threshold=None,
        enable_rerank=False,
    )
    assert len(res["results"]) == 2
    texts = {r["memory"] for r in res["results"]}
    assert any("Python" in t for t in texts) and any("Rust" in t for t in texts)

def test_search_orchestrator_threshold(populated_repository, metadata_builder, filter_processor, monkeypatch):
    repository, _ = populated_repository

    # Monkeypatch embed to produce different scores via vector store search injection
    original_search = repository.vector_store.search
    def low_score_search(query, vectors, limit, filters):
        base = original_search(query, vectors, limit, filters)
        # Adjust scores manually
        out = []
        for i, mem in enumerate(base):
            mem.score = 0.2 if i == 0 else 0.9
            out.append(mem)
        return out
    monkeypatch.setattr(repository.vector_store, "search", low_score_search)

    so = SearchOrchestrator(
        repository=repository,
        embedder=repository.embedder,
        reranker=None,
        filter_processor=filter_processor,
        metadata_builder=metadata_builder,
    )
    res = so.search_sync(
        "Alice",
        user_id="u-search",
        agent_id=None,
        run_id=None,
        filters=None,
        limit=10,
        threshold=0.5,
        enable_rerank=False,
    )
    # Only high score remains
    assert len(res["results"]) == 1
    assert res["results"][0]["memory"] in {"Alice likes Python", "Alice likes Rust"}

def test_search_orchestrator_rerank(populated_repository, metadata_builder, filter_processor):
    repository, _ = populated_repository
    so = SearchOrchestrator(
        repository=repository,
        embedder=repository.embedder,
        reranker=StubReranker(),
        filter_processor=filter_processor,
        metadata_builder=metadata_builder,
    )
    res = so.search_sync(
        "Alice",
        user_id="u-search",
        agent_id=None,
        run_id=None,
        filters=None,
        limit=10,
        threshold=None,
        enable_rerank=True,
    )
    assert len(res["results"]) == 2
    # Reranker reversed order; repository.search returns insertion order -> second memory first after rerank
    assert res["results"][0]["memory"] == "Alice likes Rust"

def test_search_orchestrator_advanced_filters(populated_repository, metadata_builder, filter_processor):
    repository, _ = populated_repository
    so = SearchOrchestrator(
        repository=repository,
        embedder=repository.embedder,
        reranker=None,
        filter_processor=filter_processor,
        metadata_builder=metadata_builder,
    )
    # Advanced operator 'AND' with simple conditions (FilterProcessor should flatten)
    filters = {"AND": [{"user_id": {"eq": "u-search"}}]}
    res = so.search_sync(
        "Alice",
        user_id="u-search",
        agent_id=None,
        run_id=None,
        filters=filters,
        limit=10,
        threshold=None,
        enable_rerank=False,
    )
    assert len(res["results"]) == 2

def test_search_orchestrator_no_results(populated_repository, metadata_builder, filter_processor):
    repository, _ = populated_repository
    so = SearchOrchestrator(
        repository=repository,
        embedder=repository.embedder,
        filter_processor=filter_processor,
        metadata_builder=metadata_builder,
    )
    res = so.search_sync(
        "Nonexistent",
        user_id="u-search",
        agent_id=None,
        run_id=None,
        filters=None,
        limit=10,
        threshold=None,
        enable_rerank=False,
    )
    assert res["results"] == []

# ---------------------------
# Async search orchestrator smoke test
# ---------------------------

@pytest.mark.asyncio
async def test_search_orchestrator_async(populated_repository, metadata_builder, filter_processor):
    repository, _ = populated_repository
    so = SearchOrchestrator(
        repository=repository,
        embedder=repository.embedder,
        filter_processor=filter_processor,
        metadata_builder=metadata_builder,
    )
    res = await so.search_async(
        "Alice",
        user_id="u-search",
        agent_id=None,
        run_id=None,
        filters=None,
        limit=10,
        threshold=None,
        enable_rerank=False,
    )
    assert len(res["results"]) == 2

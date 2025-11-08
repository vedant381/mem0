import os
from unittest.mock import patch
import pytest
from mem0.memory.main import Memory

# Edge case focused tests exercising boundary & error paths for both legacy and refactored flows.

class EmptyFactsLLM:
    """
    LLM stub that returns empty facts JSON for fact extraction and empty memory actions for planning.
    """
    def generate_response(self, messages, response_format=None):
        if response_format and response_format.get("type") == "json_object":
            # Distinguish by message count: 2 -> fact extraction, 1 -> planning (same heuristic as production)
            if len(messages) == 2 and messages[0]["role"] == "system":
                return '{"facts": []}'
            if len(messages) == 1 and messages[0]["role"] == "user":
                return '{"memory": []}'
        return "Plain response"


class PlannerNoneLLM:
    """
    Returns a NONE action referencing existing memory id 0 to validate metadata propagation in legacy planner path.
    """
    def generate_response(self, messages, response_format=None):
        if response_format and response_format.get("type") == "json_object":
            if len(messages) == 2 and messages[0]["role"] == "system":
                return '{"facts": ["Retained preference"]}'
            if len(messages) == 1 and messages[0]["role"] == "user":
                return '{"memory": [{"id": "0", "text": "Retained preference", "event": "NONE", "old_memory": "Retained preference"}]}'
        return "Plain response"


class ErrorOnUpdateLLM:
    """
    Normal fact extraction but planning returns malformed JSON to force empty actions output.
    """
    def generate_response(self, messages, response_format=None):
        if response_format and response_format.get("type") == "json_object":
            if len(messages) == 2:
                return '{"facts": ["Something new"]}'
            if len(messages) == 1:
                return '```json\n{ not valid\n```'
        return "Plain response"


class StubEmbedder:
    def embed(self, text: str, memory_action: str):
        return [len(text) % 11, sum(ord(c) for c in text) % 19, 1 if memory_action != "search" else 0]


class StubVectorRecord:
    def __init__(self, vid, payload, score=0.9):
        self.id = vid
        self.payload = payload
        self.score = score


class StubVectorStore:
    def __init__(self):
        self._items = {}

    def insert(self, vectors, ids, payloads):
        for vid, pl in zip(ids, payloads):
            self._items[vid] = StubVectorRecord(vid, pl)

    def get(self, vector_id):
        return self._items.get(vector_id)

    def update(self, vector_id, vector, payload):
        if vector_id in self._items:
            prev = self._items[vector_id]
            self._items[vector_id] = StubVectorRecord(vector_id, payload, score=prev.score)

    def delete(self, vector_id):
        self._items.pop(vector_id, None)

    def list(self, filters, limit=100):
        out = []
        for r in self._items.values():
            if all(r.payload.get(k) == v for k, v in filters.items()):
                out.append(r)
        return out[:limit]

    def search(self, query, vectors, limit, filters):
        ql = query.lower()
        out = []
        for r in self._items.values():
            if all(r.payload.get(k) == v for k, v in filters.items()):
                if ql in r.payload.get("data", "").lower():
                    out.append(r)
        return out[:limit]

    def reset(self):
        return self.__class__.reset(self)

    @classmethod
    def reset(cls, existing):
        return cls()


class StubHistoryDB:
    def __init__(self):
        self.h = {}

    def add_history(self, memory_id, prev, new, event, **kwargs):
        self.h.setdefault(memory_id, []).append({"prev": prev, "new": new, "event": event})

    def get_history(self, memory_id):
        return self.h.get(memory_id, [])


@pytest.fixture
def patch_factories():
    with patch("mem0.utils.factory.EmbedderFactory.create", return_value=StubEmbedder()), \
         patch("mem0.utils.factory.VectorStoreFactory.create", return_value=StubVectorStore()), \
         patch("mem0.utils.factory.LlmFactory.create", return_value=EmptyFactsLLM()), \
         patch("mem0.memory.storage.SQLiteManager", return_value=StubHistoryDB()):
        yield


def _make_instances(monkeypatch, patch_factories):
    # Legacy
    monkeypatch.delenv("MEM0_REFACTOR_ENABLE", raising=False)
    legacy = Memory()
    # Refactored
    monkeypatch.setenv("MEM0_REFACTOR_ENABLE", "1")
    ref = Memory()
    return legacy, ref


def test_infer_true_empty_facts(monkeypatch, patch_factories):
    legacy, ref = _make_instances(monkeypatch, patch_factories)
    msgs = [{"role": "user", "content": "No actionable info"}]
    # Both should produce zero results because facts empty -> planner not invoked / no actions
    res_legacy = legacy.add(msgs, user_id="u-empty", infer=True)
    res_ref = ref.add(msgs, user_id="u-empty", infer=True)
    assert res_legacy["results"] == []
    assert res_ref["results"] == []


def test_none_action_metadata_propagation(monkeypatch):
    with patch("mem0.utils.factory.EmbedderFactory.create", return_value=StubEmbedder()), \
         patch("mem0.utils.factory.VectorStoreFactory.create", return_value=StubVectorStore()), \
         patch("mem0.utils.factory.LlmFactory.create", return_value=PlannerNoneLLM()), \
         patch("mem0.memory.storage.SQLiteManager", return_value=StubHistoryDB()):
        # Use legacy path to exercise new planner integration
        monkeypatch.delenv("MEM0_REFACTOR_ENABLE", raising=False)
        mem = Memory()
        # Seed memory (infer False raw ADD) to create existing item id 0 mapping
        mem.add([{"role": "user", "content": "Retained preference"}], user_id="u-none", infer=False)
        # Invoke infer True with NONE action expected
        res = mem.add([{"role": "assistant", "content": "No change."}], user_id="u-none", agent_id="agentX", infer=True)
        # No ADD/UPDATE/DELETE events but existing memory should retain content; search should return memory
        search = mem.search("Retained", user_id="u-none", agent_id="agentX", rerank=False)
        assert any("Retained preference" in r["memory"] for r in search["results"])


def test_planner_malformed_json_returns_no_actions(monkeypatch):
    with patch("mem0.utils.factory.EmbedderFactory.create", return_value=StubEmbedder()), \
         patch("mem0.utils.factory.VectorStoreFactory.create", return_value=StubVectorStore()), \
         patch("mem0.utils.factory.LlmFactory.create", return_value=ErrorOnUpdateLLM()), \
         patch("mem0.memory.storage.SQLiteManager", return_value=StubHistoryDB()):
        monkeypatch.delenv("MEM0_REFACTOR_ENABLE", raising=False)
        mem = Memory()
        res = mem.add([{"role": "user", "content": "Something new"}], user_id="u-malformed", infer=True)
        assert res["results"] == []  # malformed planner output -> empty actions


def test_search_threshold_boundary(monkeypatch, patch_factories):
    legacy, ref = _make_instances(monkeypatch, patch_factories)
    # Add raw memory
    legacy.add([{"role": "user", "content": "Boundary score memory"}], user_id="u-th", infer=False)
    ref.add([{"role": "user", "content": "Boundary score memory"}], user_id="u-th", infer=False)
    # Perform search with threshold higher than stub score (0.9) to exclude vs equal threshold to include
    high = legacy.search("Boundary", user_id="u-th", threshold=0.95, rerank=False)
    assert high["results"] == []
    eq = legacy.search("Boundary", user_id="u-th", threshold=0.9, rerank=False)
    assert len(eq["results"]) == 1
    high_ref = ref.search("Boundary", user_id="u-th", threshold=0.95, rerank=False)
    assert high_ref["results"] == []
    eq_ref = ref.search("Boundary", user_id="u-th", threshold=0.9, rerank=False)
    assert len(eq_ref["results"]) == 1


def test_update_invalid_id_refactor(monkeypatch):
    with patch("mem0.utils.factory.EmbedderFactory.create", return_value=StubEmbedder()), \
         patch("mem0.utils.factory.VectorStoreFactory.create", return_value=StubVectorStore()), \
         patch("mem0.utils.factory.LlmFactory.create", return_value=EmptyFactsLLM()), \
         patch("mem0.memory.storage.SQLiteManager", return_value=StubHistoryDB()):
        monkeypatch.setenv("MEM0_REFACTOR_ENABLE", "1")
        mem = Memory()
        with pytest.raises(ValueError):
            # Repository.update should raise for invalid id
            mem.update("non-existent-id", "New text")


def test_delete_nonexistent_id_legacy(monkeypatch):
    with patch("mem0.utils.factory.EmbedderFactory.create", return_value=StubEmbedder()), \
         patch("mem0.utils.factory.VectorStoreFactory.create", return_value=StubVectorStore()), \
         patch("mem0.utils.factory.LlmFactory.create", return_value=EmptyFactsLLM()), \
         patch("mem0.memory.storage.SQLiteManager", return_value=StubHistoryDB()):
        monkeypatch.delenv("MEM0_REFACTOR_ENABLE", raising=False)
        mem = Memory()
        # Legacy delete path should succeed even if memory absent (vector_store.get returns None then .delete does nothing)
        result = mem.delete("non-existent-id")
        assert result["message"] == "Memory deleted successfully!"

# References for clarity & maintenance:
# Legacy add vector store path: [Memory._add_to_vector_store()](mem0/memory/main.py:360)
# Planner integration via UpdatePlanner: [UpdatePlanner.plan()](mem0/memory/planning/update_planner.py:73)
# Fact extraction integration: [FactExtractor.extract()](mem0/memory/extraction/fact_extractor.py:71)

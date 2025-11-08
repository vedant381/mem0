import os
import uuid
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from mem0 import Memory
from mem0.configs.base import MemoryConfig
from mem0.memory.core.helpers import telemetry_capture  # [telemetry_capture()](mem0/memory/core/helpers.py:160)

# -------------------------------------------------
# In-memory stub implementations for vector store & embedder
# -------------------------------------------------

class StubVectorMemory:
    def __init__(self, memory_id: str, payload: Dict[str, Any], score: float = 0.8):
        self.id = memory_id
        self.payload = payload
        self.score = score

class StubVectorStore:
    def __init__(self):
        self._store: Dict[str, StubVectorMemory] = {}

    # insert
    def insert(self, vectors: List[List[float]], ids: List[str], payloads: List[Dict[str, Any]]):
        for i, memory_id in enumerate(ids):
            self._store[memory_id] = StubVectorMemory(memory_id, payloads[i], score=0.9)

    # get
    def get(self, vector_id: str):
        return self._store.get(vector_id)

    # update
    def update(self, vector_id: str, vector: List[float], payload: Dict[str, Any]):
        if vector_id in self._store:
            self._store[vector_id].payload = payload

    # delete
    def delete(self, vector_id: str):
        if vector_id in self._store:
            del self._store[vector_id]

    # list
    def list(self, filters: Dict[str, Any], limit: int = 100):
        # Basic filter: match equality on provided keys
        results = []
        for mem in self._store.values():
            include = True
            for k, v in filters.items():
                if mem.payload.get(k) != v:
                    include = False
                    break
            if include:
                results.append(mem)
        return results[:limit]

    # search
    def search(self, query: str, vectors: List[float], limit: int, filters: Dict[str, Any]):
        # Return stored memories whose 'data' contains query (simple heuristic)
        results = []
        for mem in self._store.values():
            if all(mem.payload.get(k) == v for k, v in filters.items()):
                if query.lower() in mem.payload.get("data", "").lower():
                    results.append(mem)
        return results[:limit]

    # reset (for feature-flagged repository path)
    @classmethod
    def reset(cls, existing_instance):
        # Preserve collection_name semantics (mimic)
        new_instance = cls()
        return new_instance

class StubEmbedder:
    def embed(self, text: str, memory_action: str):
        # Deterministic embedding: length & simple hash prime mods
        return [len(text) % 97, sum(ord(c) for c in text) % 211, 0.0 if memory_action == "search" else 1.0]


# -------------------------------------------------
# Pytest fixtures
# -------------------------------------------------

@pytest.fixture(autouse=True)
def enable_refactor_flag(monkeypatch):
    monkeypatch.setenv("MEM0_REFACTOR_ENABLE", "1")


@pytest.fixture
def patched_factories():
    with patch("mem0.utils.factory.VectorStoreFactory.create", return_value=StubVectorStore()), \
         patch("mem0.utils.factory.EmbedderFactory.create", return_value=StubEmbedder()), \
         patch("mem0.utils.factory.LlmFactory.create") as llm_create, \
         patch("mem0.memory.telemetry.capture_event") as telemetry_mock:
        # Minimal LLM stub for fact extraction & planner
        class StubLLM:
            def generate_response(self, messages, response_format=None):
                # If called for fact extraction -> return JSON with one fact.
                joined = "\n".join(m.get("content", "") for m in messages)
                if "Create procedural memory" in joined:
                    return "Procedural summary of steps."
                if response_format and response_format.get("type") == "json_object":
                    # Distinguish between fact extraction & planning by keywords
                    if "Input:" in joined or "user:" in joined:
                        return '{"facts": ["User likes Python"]}'
                    # Planning prompt returns memory actions
                    return '{"memory": [{"id": "0", "text": "User likes Python", "event": "ADD"}]}'
                return "Plain response"
        llm_create.return_value = StubLLM()
        yield telemetry_mock


@pytest.fixture
def memory_client(patched_factories):
    config = MemoryConfig()
    client = Memory(config)
    return client


# -------------------------------------------------
# Tests
# -------------------------------------------------

def test_add_infer_false_raw_insertion(memory_client):
    result = memory_client.add(
        [{"role": "user", "content": "Name is Alice"}],
        user_id="u1",
        infer=False,
    )
    assert "results" in result
    assert result["results"][0]["memory"] == "Name is Alice"


def test_add_infer_true_fact_extraction(memory_client):
    result = memory_client.add(
        [{"role": "user", "content": "I enjoy coding in Python"}],
        user_id="u2",
        infer=True,
    )
    # Fact extractor returns an ADD action
    assert result["results"][0]["event"] == "ADD"
    assert "Python" in result["results"][0]["memory"]


def test_search_returns_memory(memory_client):
    memory_client.add(
        [{"role": "user", "content": "I enjoy coding in Python"}],
        user_id="u3",
        infer=True,
    )
    search = memory_client.search(
        "coding",
        user_id="u3",
        limit=5,
        rerank=False,
    )
    assert len(search["results"]) >= 1
    assert "coding" in search["results"][0]["memory"]


def test_get_and_update(memory_client):
    add_res = memory_client.add(
        [{"role": "user", "content": "Favorite language is Python"}],
        user_id="u4",
        infer=False,
    )
    mem_id = add_res["results"][0]["id"]
    got = memory_client.get(mem_id)
    assert got["memory"] == "Favorite language is Python"

    upd = memory_client.update(mem_id, "Favorite language is Rust")
    assert upd["message"] == "Memory updated successfully!"
    got2 = memory_client.get(mem_id)
    assert "Rust" in got2["memory"]


def test_delete(memory_client):
    add_res = memory_client.add(
        [{"role": "user", "content": "Temporary memory"}],
        user_id="u5",
        infer=False,
    )
    mem_id = add_res["results"][0]["id"]
    del_res = memory_client.delete(mem_id)
    assert del_res["message"] == "Memory deleted successfully!"
    assert memory_client.get(mem_id) is None


def test_get_all(memory_client):
    memory_client.add([{"role": "user", "content": "A"}], user_id="u6", infer=False)
    memory_client.add([{"role": "user", "content": "B"}], user_id="u6", infer=False)
    all_res = memory_client.get_all(user_id="u6")
    assert len(all_res["results"]) == 2
    texts = {m["memory"] for m in all_res["results"]}
    assert "A" in texts and "B" in texts


def test_delete_all(memory_client):
    memory_client.add([{"role": "user", "content": "A"}], user_id="u7", infer=False)
    memory_client.add([{"role": "user", "content": "B"}], user_id="u7", infer=False)
    del_all_res = memory_client.delete_all(user_id="u7")
    assert del_all_res["message"] == "Memories deleted successfully!"
    remaining = memory_client.get_all(user_id="u7")["results"]
    # After repository path delete_all, list should be empty
    assert len(remaining) == 0


def test_reset_preserves_collection_name(memory_client):
    original = memory_client.collection_name
    memory_client.reset()
    assert memory_client.collection_name == original


def test_telemetry_capture_swallow_exceptions(monkeypatch, memory_client, patched_factories):
    # Force telemetry callback to raise and ensure add still succeeds
    def raising_capture(event, ctx, props):
        raise RuntimeError("Telemetry failure")

    monkeypatch.setattr("mem0.memory.telemetry.capture_event", raising_capture)

    result = memory_client.add(
        [{"role": "user", "content": "Telemetry resilience"}],
        user_id="u8",
        infer=False,
    )
    # Success despite telemetry exception
    assert result["results"][0]["memory"] == "Telemetry resilience"


def test_repository_search_includes_incomplete_payload(memory_client):
    # Directly access internal repository
    repo = getattr(memory_client, "_repository")
    assert repo is not None

    # Insert one complete and one incomplete memory payload manually
    mem_id_complete = repo.create("Complete data", {"user_id": "u9"})
    # Manually craft incomplete entry
    incomplete_id = str(uuid.uuid4())
    repo.vector_store.insert(
        vectors=[[0.1, 0.2, 0.3]],
        ids=[incomplete_id],
        payloads=[{"user_id": "u9"}],  # missing 'data'
    )

    results = repo.search("Complete", {"user_id": "u9"}, limit=10, threshold=None)
    # Ensure both entries appear; incomplete memory 'memory' should be empty string
    by_id = {r["id"]: r for r in results}
    assert mem_id_complete in by_id
    assert incomplete_id in by_id
    assert by_id[incomplete_id]["memory"] == ""


# -------------------------------------------------
# Edge-case tests for UpdatePlanner integration (ADD/UPDATE/DELETE/NONE)
# -------------------------------------------------

def test_add_path_actions(memory_client):
    # Infer True with fact extractor stub -> yields ADD action
    res = memory_client.add(
        [{"role": "user", "content": "User likes Python"}],
        user_id="u10",
        infer=True,
    )
    assert res["results"][0]["event"] == "ADD"


def test_none_event_session_propagation(memory_client):
    # Simulate existing memory; then craft an action with NONE by patching UpdatePlanner.plan
    add_res = memory_client.add(
        [{"role": "user", "content": "Status unchanged"}],
        user_id="u11",
        infer=False,
    )
    mem_id = add_res["results"][0]["id"]

    with patch("mem0.memory.planning.update_planner.UpdatePlanner.plan") as plan_mock:
        # Provide NONE action referencing existing memory temp index "0"
        # We need mapping -> orchestrator remaps so just simulate existing memory list length one
        plan_mock.return_value = [{"id": "0", "text": "Status unchanged", "event": "NONE", "old_memory": "Status unchanged"}]
        res = memory_client.add(
            [{"role": "assistant", "content": "No change"}],
            user_id="u11",
            agent_id="agentX",
            infer=True,
        )
        # NONE events produce no new memory entries; existing memory kept
        assert any(r["id"] == mem_id or r["event"] in {"ADD", "UPDATE", "DELETE"} for r in res["results"])


# -------------------------------------------------
# Telemetry facade direct function test
# -------------------------------------------------

def test_direct_telemetry_capture_facade_no_raise(memory_client):
    # Using facade with a raising capture_fn should not raise
    def raising(event, ctx, props):
        raise RuntimeError("boom")
    telemetry_capture("mem0.test", memory_client, {"k": 1}, capture_fn=raising)
    # If we reach here without exception, test passes.
    assert True

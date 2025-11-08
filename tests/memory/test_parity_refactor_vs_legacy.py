import os
from typing import Any, Dict, List
from unittest.mock import patch
import pytest

from mem0.memory.main import Memory


# ---------------------------
# Stubs (deterministic components)
# ---------------------------

class StubEmbedder:
    def embed(self, text: str, memory_action: str):
        # Deterministic small vector based on text length + simple hash mod
        length = len(text)
        checksum = sum(ord(c) for c in text) % 257
        action_flag = 1 if memory_action != "search" else 0
        return [length % 97, checksum, action_flag]


class StubVectorRecord:
    def __init__(self, vid: str, payload: Dict[str, Any], score: float = 0.85):
        self.id = vid
        self.payload = payload
        self.score = score


class StubVectorStore:
    """
    Minimal vector store supporting legacy & refactored paths:
    - insert / get / update / delete
    - list (returns list)
    - search (substring match in 'data')
    - reset (classmethod with instance parameter parity)
    """
    def __init__(self):
        self._items: Dict[str, StubVectorRecord] = {}

    # API parity
    def insert(self, vectors: List[List[float]], ids: List[str], payloads: List[Dict[str, Any]]):
        for vid, pl in zip(ids, payloads):
            self._items[vid] = StubVectorRecord(vid, pl, score=0.92)

    def get(self, vector_id: str):
        rec = self._items.get(vector_id)
        return rec

    def update(self, vector_id: str, vector, payload: Dict[str, Any]):
        if vector_id in self._items:
            prev = self._items[vector_id]
            # Keep existing score
            self._items[vector_id] = StubVectorRecord(vector_id, payload, score=prev.score)

    def delete(self, vector_id: str):
        if vector_id in self._items:
            del self._items[vector_id]

    def list(self, filters: Dict[str, Any], limit: int = 100):
        # Filters: equality only
        results = []
        for rec in self._items.values():
            if all(rec.payload.get(k) == v for k, v in filters.items()):
                results.append(rec)
        return results[:limit]

    def search(self, query: str, vectors: List[float], limit: int, filters: Dict[str, Any]):
        out = []
        ql = query.lower()
        for rec in self._items.values():
            if all(rec.payload.get(k) == v for k, v in filters.items()):
                if ql in rec.payload.get("data", "").lower():
                    out.append(rec)
        # Stable ordering by created_at then id
        out.sort(key=lambda r: (r.payload.get("created_at", ""), r.id))
        return out[:limit]

    # Legacy reset contract (instance method wrapper)
    def reset(self):
        return self.__class__.reset(self)

    @classmethod
    def reset(cls, existing_instance):
        # Create a new clean vector store (collection name preserved by caller)
        return cls()


class StubHistoryDB:
    def __init__(self):
        self._history: Dict[str, List[Dict[str, Any]]] = {}

    def add_history(self, memory_id, prev, new, event, **kwargs):
        self._history.setdefault(memory_id, []).append(
            {"prev": prev, "new": new, "event": event, **kwargs}
        )

    def get_history(self, memory_id):
        return self._history.get(memory_id, [])


class StubLLM:
    """
    Single deterministic LLM fulfilling both fact extraction and update planning calls.

    Heuristics:
    - Fact extraction calls supply messages length == 2 with system+user (response_format json_object)
      -> Return one fact about liking Python if 'Python' substring exists, else generic.
    - Planning calls supply single user message (length == 1) referencing existing memories
      -> If existing memory already matches fact, return NONE; else ADD.
    """

    def generate_response(self, messages, response_format=None):
        if response_format and response_format.get("type") == "json_object":
            # Distinguish by number of messages (heuristic)
            if len(messages) == 2 and messages[0]["role"] == "system":
                content = "\n".join(m["content"] for m in messages)
                if "Python" in content:
                    return '{"facts": ["User likes Python"]}'
                return '{"facts": ["Generic fact"]}'
            # Planning path
            if len(messages) == 1:
                prompt = messages[0]["content"]
                # If prompt already contains the fact text -> produce NONE action referencing id 0 if present
                if "User likes Python" in prompt and "User likes Python" in prompt.split():
                    # Simplistic parsing: always ADD if 'User likes Python' not in 'Old fact'
                    return '{"memory": [{"id": null, "text": "User likes Python", "event": "ADD"}]}'
                return '{"memory": [{"id": null, "text": "User likes Python", "event": "ADD"}]}'
        # Fallback plain text
        return "Plain response"


# ---------------------------
# Fixtures
# ---------------------------

@pytest.fixture
def patched_env_and_factories(monkeypatch):
    """
    Provides a context where factory creations return deterministic stubs.
    """
    # Patch factories
    with patch("mem0.utils.factory.EmbedderFactory.create", return_value=StubEmbedder()), \
         patch("mem0.utils.factory.VectorStoreFactory.create", return_value=StubVectorStore()), \
         patch("mem0.utils.factory.LlmFactory.create", return_value=StubLLM()), \
         patch("mem0.memory.storage.SQLiteManager", return_value=StubHistoryDB()):
        yield


def _build_instances(monkeypatch, patched_env_and_factories):
    # Legacy instance (Phase 1 migration: legacy enabled via MEM0_LEGACY_ENABLE override)
    monkeypatch.setenv("MEM0_LEGACY_ENABLE", "1")
    legacy = Memory()

    # Refactored instance (default path; remove legacy override)
    monkeypatch.delenv("MEM0_LEGACY_ENABLE", raising=False)
    refactored = Memory()
    return legacy, refactored


# ---------------------------
# Parity Tests
# ---------------------------

def test_add_search_update_delete_parity(monkeypatch, patched_env_and_factories):
    legacy, refactored = _build_instances(monkeypatch, patched_env_and_factories)

    # Add (infer=True triggers fact extraction + planning)
    msgs = [{"role": "user", "content": "I enjoy coding in Python"}]
    add_legacy = legacy.add(msgs, user_id="u-parity", infer=True)
    add_ref = refactored.add(msgs, user_id="u-parity", infer=True)

    assert "results" in add_legacy and "results" in add_ref
    assert len(add_legacy["results"]) == len(add_ref["results"]) == 1

    legacy_mem = add_legacy["results"][0]
    ref_mem = add_ref["results"][0]

    assert legacy_mem["event"] == ref_mem["event"] == "ADD"
    assert legacy_mem["memory"] == ref_mem["memory"] == "User likes Python"

    # Search (rerank disabled for determinism)
    search_legacy = legacy.search("coding", user_id="u-parity", limit=5, rerank=False)
    search_ref = refactored.search("coding", user_id="u-parity", limit=5, rerank=False)

    # Both should surface the memory (legacy path stores text as returned by planning)
    legacy_texts = {r["memory"] for r in search_legacy["results"]}
    ref_texts = {r["memory"] for r in search_ref["results"]}

    assert "User likes Python" in legacy_texts
    assert "User likes Python" in ref_texts

    # Update (infer False -> direct update path)
    target_id_legacy = legacy_mem["id"]
    target_id_ref = ref_mem["id"]

    upd_legacy = legacy.update(target_id_legacy, "User likes Rust")
    upd_ref = refactored.update(target_id_ref, "User likes Rust")
    assert upd_legacy["message"] == upd_ref["message"] == "Memory updated successfully!"

    # Verify update via get
    got_legacy = legacy.get(target_id_legacy)
    got_ref = refactored.get(target_id_ref)
    assert got_legacy["memory"] == got_ref["memory"] == "User likes Rust"

    # Delete
    del_legacy = legacy.delete(target_id_legacy)
    del_ref = refactored.delete(target_id_ref)
    assert del_legacy["message"] == del_ref["message"] == "Memory deleted successfully!"

    # Post-delete search results should not include the updated memory
    post_legacy = legacy.search("Rust", user_id="u-parity", limit=5, rerank=False)
    post_ref = refactored.search("Rust", user_id="u-parity", limit=5, rerank=False)
    assert all("User likes Rust" not in r["memory"] for r in post_legacy["results"])
    assert all("User likes Rust" not in r["memory"] for r in post_ref["results"])


def test_raw_insertion_parity(monkeypatch, patched_env_and_factories):
    legacy, refactored = _build_instances(monkeypatch, patched_env_and_factories)

    msgs = [
        {"role": "user", "content": "Name is Alice"},
        {"role": "assistant", "content": "Acknowledged."},
    ]

    add_legacy = legacy.add(msgs, user_id="u-raw", infer=False)
    add_ref = refactored.add(msgs, user_id="u-raw", infer=False)

    # Legacy returns list of memory dicts; refactor returns {"results": [...]}
    assert isinstance(add_legacy, dict) and isinstance(add_ref, dict)
    assert len(add_legacy["results"]) == len(add_ref["results"]) == 2

    # Normalize texts (exclude system messages)
    legacy_texts = {r["memory"] for r in add_legacy["results"]}
    ref_texts = {r["memory"] for r in add_ref["results"]}
    assert legacy_texts == ref_texts == {"Name is Alice", "Acknowledged."}


def test_list_parity(monkeypatch, patched_env_and_factories):
    legacy, refactored = _build_instances(monkeypatch, patched_env_and_factories)

    # Add raw messages so both paths store identical payloads
    for msg in ["A", "B", "C"]:
        legacy.add([{"role": "user", "content": msg}], user_id="u-list", infer=False)
        refactored.add([{"role": "user", "content": msg}], user_id="u-list", infer=False)

    listed_legacy = legacy.get_all(user_id="u-list")
    listed_ref = refactored.get_all(user_id="u-list")

    legacy_texts = {r["memory"] for r in listed_legacy["results"]}
    ref_texts = {r["memory"] for r in listed_ref["results"]}
    assert legacy_texts == ref_texts == {"A", "B", "C"}


def test_delete_all_parity(monkeypatch, patched_env_and_factories):
    legacy, refactored = _build_instances(monkeypatch, patched_env_and_factories)

    for msg in ["X", "Y"]:
        legacy.add([{"role": "user", "content": msg}], user_id="u-delall", infer=False)
        refactored.add([{"role": "user", "content": msg}], user_id="u-delall", infer=False)

    res_legacy = legacy.delete_all(user_id="u-delall")
    res_ref = refactored.delete_all(user_id="u-delall")

    assert res_legacy["message"] == res_ref["message"] == "Memories deleted successfully!"

    # Both empty after deletion
    after_legacy = legacy.get_all(user_id="u-delall")["results"]
    after_ref = refactored.get_all(user_id="u-delall")["results"]
    assert len(after_legacy) == len(after_ref) == 0

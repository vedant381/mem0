import os
import time
import statistics
from typing import List, Dict
from unittest.mock import patch
import uuid

import pytest

from mem0.memory.main import Memory

# ---------------------------
# Deterministic stubs to avoid external latency
# ---------------------------

class StubEmbedder:
    def embed(self, text: str, memory_action: str):
        # Very cheap deterministic embedding
        return [len(text) % 97, sum(ord(c) for c in text) % 211, 1 if memory_action != "search" else 0]

class StubVectorRecord:
    def __init__(self, vid: str, payload: Dict, score: float = 0.85):
        self.id = vid
        self.payload = payload
        self.score = score

class StubVectorStore:
    def __init__(self):
        self._items: Dict[str, StubVectorRecord] = {}

    def insert(self, vectors: List[List[float]], ids: List[str], payloads: List[Dict]):
        for vid, pl in zip(ids, payloads):
            self._items[vid] = StubVectorRecord(vid, pl, score=0.9)

    def get(self, vector_id: str):
        return self._items.get(vector_id)

    def update(self, vector_id: str, vector, payload: Dict):
        if vector_id in self._items:
            prev = self._items[vector_id]
            self._items[vector_id] = StubVectorRecord(vector_id, payload, score=prev.score)

    def delete(self, vector_id: str):
        self._items.pop(vector_id, None)

    def list(self, filters: Dict, limit: int = 100):
        out = []
        for rec in self._items.values():
            if all(rec.payload.get(k) == v for k, v in filters.items()):
                out.append(rec)
        return out[:limit]

    def search(self, query: str, vectors: List[float], limit: int, filters: Dict):
        ql = query.lower()
        out = []
        for rec in self._items.values():
            if all(rec.payload.get(k) == v for k, v in filters.items()):
                if ql in rec.payload.get("data", "").lower():
                    out.append(rec)
        return out[:limit]

    def reset(self):
        return self.__class__.reset(self)

    @classmethod
    def reset(cls, existing_instance):
        return cls()

class StubHistoryDB:
    def __init__(self):
        self._history: Dict[str, List[Dict]] = {}

    def add_history(self, memory_id, prev, new, event, **kwargs):
        self._history.setdefault(memory_id, []).append({"prev": prev, "new": new, "event": event})

    def get_history(self, memory_id):
        return self._history.get(memory_id, [])


class StubLLM:
    def generate_response(self, messages, response_format=None):
        # Fast deterministic responses
        if response_format and response_format.get("type") == "json_object":
            # Fact extraction: return one fact
            if len(messages) == 2 and messages[0]["role"] == "system":
                return '{"facts": ["User likes Python"]}'
            # Planning: always ADD one memory
            return '{"memory": [{"id": null, "text": "User likes Python", "event": "ADD"}]}'
        return "Plain response"


@pytest.fixture(autouse=True)
def patch_factories():
    with patch("mem0.utils.factory.EmbedderFactory.create", return_value=StubEmbedder()), \
         patch("mem0.utils.factory.VectorStoreFactory.create", return_value=StubVectorStore()), \
         patch("mem0.utils.factory.LlmFactory.create", return_value=StubLLM()), \
         patch("mem0.memory.storage.SQLiteManager", return_value=StubHistoryDB()):
        yield


def _bench(fn, iterations: int) -> Dict[str, float]:
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return {
        "count": iterations,
        "total_sec": sum(times),
        "mean_sec": statistics.mean(times),
        "p95_sec": statistics.quantiles(times, n=100)[94] if len(times) >= 20 else max(times),
        "min_sec": min(times),
        "max_sec": max(times),
    }


def _build_messages(i: int):
    return [{"role": "user", "content": f"Message {i} - I enjoy coding in Python #{uuid.uuid4()}"}]


@pytest.mark.performance
def test_performance_add_and_search_parity(capsys):
    """
    Benchmarks legacy vs refactored pipeline for add(infer=True) + search throughput.

    Outputs metrics to stdout for manual inspection (not strict assertions unless extreme regression).
    """
    iterations = int(os.environ.get("MEM0_PERF_ITER", "30"))

    # Legacy instance
    os.environ.pop("MEM0_REFACTOR_ENABLE", None)
    legacy = Memory()

    # Refactored instance
    os.environ["MEM0_REFACTOR_ENABLE"] = "1"
    refactored = Memory()

    # Benchmark ADD (infer True)
    legacy_add_metrics = _bench(lambda: legacy.add(_build_messages(1), user_id="u-perf", infer=True), iterations)
    ref_add_metrics = _bench(lambda: refactored.add(_build_messages(1), user_id="u-perf", infer=True), iterations)

    # Benchmark SEARCH (simple query)
    def legacy_search():
        legacy.search("coding", user_id="u-perf", limit=5, rerank=False)

    def ref_search():
        refactored.search("coding", user_id="u-perf", limit=5, rerank=False)

    legacy_search_metrics = _bench(legacy_search, iterations)
    ref_search_metrics = _bench(ref_search, iterations)

    # Emit results
    print("=== Performance Benchmarks (seconds) ===")
    print("Iterations:", iterations)
    print("ADD Legacy:", legacy_add_metrics)
    print("ADD Refactored:", ref_add_metrics)
    print("SEARCH Legacy:", legacy_search_metrics)
    print("SEARCH Refactored:", ref_search_metrics)

    # Soft sanity assertion: refactored not worse by >5x mean add time
    assert ref_add_metrics["mean_sec"] < legacy_add_metrics["mean_sec"] * 5, "Refactor ADD path excessively slower"

    # Soft sanity assertion for search
    assert ref_search_metrics["mean_sec"] < legacy_search_metrics["mean_sec"] * 5, "Refactor SEARCH path excessively slower"

    # Ensure at least one memory result present in both paths for final search
    final_legacy = legacy.search("Python", user_id="u-perf", limit=5, rerank=False)
    final_ref = refactored.search("Python", user_id="u-perf", limit=5, rerank=False)
    assert final_legacy["results"] and final_ref["results"]

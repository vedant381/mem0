"""
MemoryRepository: Extracted CRUD/search logic from monolith [`_create_memory`](mem0/memory/main.py:1067),
[`_update_memory`](mem0/memory/main.py:1134), [`_delete_memory`](mem0/memory/main.py:1188),
[`_get_all_from_vector_store`](mem0/memory/main.py:711), [`_search_vector_store`](mem0/memory/main.py:946).

This repository centralizes:
- Memory creation / update / deletion
- Formatting payloads into MemoryRecord dicts
- Listing and searching with threshold filtering
- Resetting vector store while preserving collection name

Feature flag MEM0_REFACTOR_ENABLE controls adoption via [`is_refactor_enabled()`](mem0/memory/flags/feature_flags.py:5).
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import pytz

from mem0.memory.flags.feature_flags import is_refactor_enabled

logger = logging.getLogger(__name__)


PROMOTED_KEYS = [
    "user_id",
    "agent_id",
    "run_id",
    "actor_id",
    "role",
]

CORE_KEYS = {"data", "hash", "created_at", "updated_at", "id", *PROMOTED_KEYS}


class MemoryRepository:
    """
    Repository facade over vector store + history (SQLite).

    Does NOT perform fact extraction or planning; it is a persistence concern only.
    """

    def __init__(
        self,
        *,
        vector_store,
        embedder,
        history_db,
        timezone: str = "US/Pacific",
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.history_db = history_db
        self.timezone = timezone

    # ---------- Formatting Helpers ----------

    def _now(self) -> str:
        return datetime.now(pytz.timezone(self.timezone)).isoformat()

    def _format_memory(self, mem, include_score: bool = True) -> Dict[str, Any]:
        """
        Convert raw vector store memory object to API shape (mirrors [`Memory.get`](mem0/memory/main.py:610)
        and list/search helpers).
        """
        payload = getattr(mem, "payload", {}) or {}
        record: Dict[str, Any] = {
            "id": getattr(mem, "id", None),
            "memory": payload.get("data", ""),
            "hash": payload.get("hash"),
            "created_at": payload.get("created_at"),
            "updated_at": payload.get("updated_at"),
        }
        if include_score and hasattr(mem, "score"):
            record["score"] = getattr(mem, "score")

        for key in PROMOTED_KEYS:
            if key in payload:
                record[key] = payload[key]

        additional = {k: v for k, v in payload.items() if k not in CORE_KEYS}
        if additional:
            record["metadata"] = additional
        return record

    # ---------- CRUD Operations -------------

    def create(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        existing_embeddings: Optional[Dict[str, Any]] = None,
        memory_action: str = "add",
    ) -> str:
        """
        Create memory (extracted from [`_create_memory`](mem0/memory/main.py:1067)).

        existing_embeddings allows reuse to avoid recomputing embedding for same text.
        """
        embeddings = (
            existing_embeddings[text]
            if existing_embeddings and text in existing_embeddings
            else self.embedder.embed(text, memory_action)
        )
        memory_id = str(uuid.uuid4())
        meta = dict(metadata or {})
        meta["data"] = text
        meta["hash"] = hashlib.md5(text.encode()).hexdigest()
        meta["created_at"] = self._now()

        self.vector_store.insert(vectors=[embeddings], ids=[memory_id], payloads=[meta])

        # History record (ADD)
        self.history_db.add_history(
            memory_id,
            None,
            text,
            "ADD",
            created_at=meta["created_at"],
            actor_id=meta.get("actor_id"),
            role=meta.get("role"),
        )
        return memory_id

    def update(
        self,
        memory_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        existing_embeddings: Optional[Dict[str, Any]] = None,
        memory_action: str = "update",
    ) -> str:
        """
        Update memory (extracted from [`_update_memory`](mem0/memory/main.py:1134)).
        """
        existing = self.vector_store.get(vector_id=memory_id)
        if not existing:
            raise ValueError(f"Invalid memory_id '{memory_id}'")

        prev_value = existing.payload.get("data")
        new_meta = dict(metadata or {})
        new_meta["data"] = text
        new_meta["hash"] = hashlib.md5(text.encode()).hexdigest()
        new_meta["created_at"] = existing.payload.get("created_at")
        new_meta["updated_at"] = self._now()

        # Preserve session identifiers if not overridden
        for k in PROMOTED_KEYS:
            if k in existing.payload and k not in new_meta:
                new_meta[k] = existing.payload[k]

        embeddings = (
            existing_embeddings[text]
            if existing_embeddings and text in existing_embeddings
            else self.embedder.embed(text, memory_action)
        )

        self.vector_store.update(vector_id=memory_id, vector=embeddings, payload=new_meta)

        self.history_db.add_history(
            memory_id,
            prev_value,
            text,
            "UPDATE",
            created_at=new_meta["created_at"],
            updated_at=new_meta["updated_at"],
            actor_id=new_meta.get("actor_id"),
            role=new_meta.get("role"),
        )
        return memory_id

    def delete(self, memory_id: str) -> str:
        """
        Delete memory (extracted from [`_delete_memory`](mem0/memory/main.py:1188)).
        """
        existing = self.vector_store.get(vector_id=memory_id)
        prev_value = existing.payload.get("data", "") if existing else ""
        self.vector_store.delete(vector_id=memory_id)
        self.history_db.add_history(
            memory_id,
            prev_value,
            None,
            "DELETE",
            actor_id=existing.payload.get("actor_id") if existing else None,
            role=existing.payload.get("role") if existing else None,
            is_deleted=1,
        )
        return memory_id

    def get(self, memory_id: str) -> Optional[Dict[str, Any]]:
        existing = self.vector_store.get(vector_id=memory_id)
        if not existing:
            return None
        return self._format_memory(existing, include_score=False)

    def list(self, filters: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
        """
        List memories (extracted core from [`_get_all_from_vector_store`](mem0/memory/main.py:711)).
        """
        raw = self.vector_store.list(filters=filters, limit=limit)
        actual = raw[0] if isinstance(raw, (tuple)) and raw else raw
        return [self._format_memory(m, include_score=False) for m in actual]

    def search(
        self,
        query: str,
        filters: Dict[str, Any],
        limit: int,
        threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search memories (extracted from [`_search_vector_store`](mem0/memory/main.py:946)).
        """
        embeddings = self.embedder.embed(query, "search")
        memories = self.vector_store.search(
            query=query,
            vectors=embeddings,
            limit=limit,
            filters=filters,
        )
        results: List[Dict[str, Any]] = []
        seen_ids = set()
        seen_content_scope = set()
        for mem in memories:
            formatted = self._format_memory(mem, include_score=True)
            mem_id = formatted.get("id")
            content_key = (
                formatted.get("memory"),
                formatted.get("user_id"),
                formatted.get("agent_id"),
                formatted.get("run_id"),
            )
            # Skip duplicates (same semantic content & session scope or same id)
            if mem_id in seen_ids or content_key in seen_content_scope:
                continue
            if threshold is None or (formatted.get("score") is not None and formatted["score"] >= threshold):
                results.append(formatted)
                if mem_id:
                    seen_ids.add(mem_id)
                seen_content_scope.add(content_key)
        return results

    # ---------- Reset Logic -------------

    def reset(self):
        """
        Reset vector store collection while preserving collection_name per test
        [`test_collection_name_preserved_after_reset`](tests/test_memory.py:78).
        """
        if hasattr(self.vector_store, "reset"):
            self.vector_store = self.vector_store.__class__.reset(self.vector_store)  # type: ignore
        else:
            # Fallback similar to legacy path
            if hasattr(self.vector_store, "delete_col"):
                self.vector_store.delete_col()
            provider = self.vector_store.__class__
            # Recreate using existing config object if accessible
            if hasattr(self.vector_store, "config"):
                self.vector_store = provider(self.vector_store.config)  # type: ignore

    # ---------- Factory Helpers -------------

    @classmethod
    def maybe_create(
        cls,
        *,
        vector_store,
        embedder,
        history_db,
        timezone: str = "US/Pacific",
    ) -> Optional["MemoryRepository"]:
        """
        Conditional creation based on feature flag.
        """
        if not is_refactor_enabled():
            return None
        return cls(
            vector_store=vector_store,
            embedder=embedder,
            history_db=history_db,
            timezone=timezone,
        )


__all__ = ["MemoryRepository", "PROMOTED_KEYS", "CORE_KEYS"]

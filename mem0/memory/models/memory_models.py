"""
Typed models for refactored memory pipeline.

Derived from legacy ad-hoc dict structures:
- Action entries built in planning loop [`_add_to_vector_store`](mem0/memory/main.py:523-591)
- Existing memory formatting in get/list/search methods (e.g. [`_get_all_from_vector_store`](mem0/memory/main.py:711), [`_search_vector_store`](mem0/memory/main.py:946))

Models:
- MemoryRecord: unified representation of a stored memory item (optionally includes score & metadata)
- RetrievedFact: extracted fact plus optional embeddings cache and matches
- MemoryAction: planned update operation (ADD / UPDATE / DELETE / NONE)
- ActionPlan: container for list[MemoryAction]

These Pydantic models aid validation and test assertions when comparing pre/post refactor outputs.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum

from pydantic import BaseModel, Field


class MemoryEvent(str, Enum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    NONE = "NONE"


class MemoryRecord(BaseModel):
    id: str
    memory: str = Field(default="")
    hash: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    run_id: Optional[str] = None
    actor_id: Optional[str] = None
    role: Optional[str] = None
    score: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None

    @classmethod
    def from_payload(cls, vector_id: str, payload: Dict[str, Any], score: Optional[float] = None):
        promoted = {
            k: payload.get(k)
            for k in [
                "user_id",
                "agent_id",
                "run_id",
                "actor_id",
                "role",
            ]
            if k in payload
        }
        core = {
            "id": vector_id,
            "memory": payload.get("data", ""),
            "hash": payload.get("hash"),
            "created_at": payload.get("created_at"),
            "updated_at": payload.get("updated_at"),
            "score": score,
            **promoted,
        }
        additional = {
            k: v
            for k, v in payload.items()
            if k
            not in {
                "data",
                "hash",
                "created_at",
                "updated_at",
                "id",
                *promoted.keys(),
            }
        }
        if additional:
            core["metadata"] = additional
        return cls(**core)


class RetrievedFact(BaseModel):
    text: str
    embeddings: Optional[List[float]] = None
    existing_matches: List[MemoryRecord] = Field(default_factory=list)

    def add_match(self, record: MemoryRecord):
        self.existing_matches.append(record)


class MemoryAction(BaseModel):
    id: Optional[str] = None  # temp index or existing UUID mapping key
    text: str
    event: MemoryEvent
    old_memory: Optional[str] = None

    def is_write(self) -> bool:
        return self.event in {MemoryEvent.ADD, MemoryEvent.UPDATE, MemoryEvent.DELETE}

    def apply_to_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Produce updated metadata for this action (does not write to store; caller handles).
        """
        new_meta = dict(metadata)
        if self.event == MemoryEvent.DELETE:
            return new_meta
        new_meta["data"] = self.text
        new_meta["hash"] = metadata.get("hash")
        return new_meta


class ActionPlan(BaseModel):
    actions: List[MemoryAction] = Field(default_factory=list)

    def writes(self) -> List[MemoryAction]:
        return [a for a in self.actions if a.is_write()]

    def has_updates(self) -> bool:
        return any(a.event == MemoryEvent.UPDATE for a in self.actions)

    def add_action(self, action: MemoryAction):
        self.actions.append(action)


__all__ = [
    "MemoryEvent",
    "MemoryRecord",
    "RetrievedFact",
    "MemoryAction",
    "ActionPlan",
]

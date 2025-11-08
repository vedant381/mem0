"""
MetadataBuilder: extracted from legacy helper [`_build_filters_and_metadata`](mem0/memory/main.py:87).

Responsibility:
- Validate presence of at least one session identifier (user_id / agent_id / run_id).
- Produce:
    processed_metadata: template metadata for storage (includes provided session ids + user metadata)
    effective_filters: filters for querying (includes session ids + actor_id if supplied)

Differences vs legacy:
- Encapsulated in a class for easier mocking/testing.
- Raises Mem0ValidationError identical to original behavior.

Usage:
    builder = MetadataBuilder()
    processed_meta, effective_filters = builder.build(
        user_id=..., agent_id=..., run_id=..., actor_id=..., input_metadata=..., input_filters=...
    )
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Optional, Tuple

from mem0.exceptions import ValidationError as Mem0ValidationError


class MetadataBuilder:
    """
    Build metadata and query filters (ported from [`_build_filters_and_metadata`](mem0/memory/main.py:87)).
    """

    REQUIRED_MESSAGE = "At least one of 'user_id', 'agent_id', or 'run_id' must be provided."

    def build(
        self,
        *,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        actor_id: Optional[str] = None,
        input_metadata: Optional[Dict[str, Any]] = None,
        input_filters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Returns (processed_metadata, effective_filters).
        """
        base_metadata = deepcopy(input_metadata) if input_metadata else {}
        effective_filters = deepcopy(input_filters) if input_filters else {}

        session_ids_provided = []

        if user_id:
            base_metadata["user_id"] = user_id
            effective_filters["user_id"] = user_id
            session_ids_provided.append("user_id")

        if agent_id:
            base_metadata["agent_id"] = agent_id
            effective_filters["agent_id"] = agent_id
            session_ids_provided.append("agent_id")

        if run_id:
            base_metadata["run_id"] = run_id
            effective_filters["run_id"] = run_id
            session_ids_provided.append("run_id")

        if not session_ids_provided:
            raise Mem0ValidationError(
                message=self.REQUIRED_MESSAGE,
                error_code="VALIDATION_001",
                details={
                    "provided_ids": {
                        "user_id": user_id,
                        "agent_id": agent_id,
                        "run_id": run_id,
                    }
                },
                suggestion="Provide at least one identifier to scope the memory operation.",
            )

        resolved_actor_id = actor_id or effective_filters.get("actor_id")
        if resolved_actor_id:
            effective_filters["actor_id"] = resolved_actor_id

        return base_metadata, effective_filters


__all__ = ["MetadataBuilder"]

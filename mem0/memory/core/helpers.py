"""
Core helper utilities for refactored memory pipeline.

This module consolidates duplicated logic that previously lived inside the monolith
[`main.py`](mem0/memory/main.py:1):

Functions centralised:
- build_filters_and_metadata(): extracted from private helper `_build_filters_and_metadata`
  (duplicate logic for sync + async paths).
- normalize_messages_input(): converts str | dict | list[dict] into list[dict] (used in add paths).
- ensure_session_scope_present(): validates that at least one of user_id / agent_id / run_id is present
  (search, get_all, delete_all preconditions).
- telemetry_capture(): resilient wrapper around [`capture_event`](mem0/memory/telemetry.py:1) to avoid scattered try/except.
- is_refactor_active(): single point to query feature flag (mirrors direct calls to
  [`is_refactor_enabled()`](mem0/memory/flags/feature_flags.py:5)).
- to_thread(): lightweight async helper (semantic alias) for readability in orchestrators / async repository bridging.

Rationale:
By consolidating these behaviors we reduce:
- Argument validation duplication across sync/async Memory + orchestrators
- Subtle divergence risk (e.g. metadata building)
- Boilerplate try/except around telemetry
- Repetitive feature flag branching

Migration Plan:
1. Introduce this module (no in-place changes yet)  (CURRENT STEP)
2. Replace internal `_build_filters_and_metadata` usage in [`Memory.add()`](mem0/memory/main.py:308),
   [`Memory.get_all()`](mem0/memory/main.py:709), [`Memory.search()`](mem0/memory/main.py:816),
   and corresponding async methods with imports from this module.
3. Remove the old `_build_filters_and_metadata` from main once all call sites updated.
4. (Optional) Replace direct capture_event invocations with telemetry_capture facade.

All helper functions are pure / side-effect free except telemetry_capture.

"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from mem0.exceptions import ValidationError as Mem0ValidationError
from mem0.memory.flags.feature_flags import is_refactor_enabled
from mem0.memory.telemetry import capture_event


# ----------------------------
# Metadata & Filter Construction
# ----------------------------

def build_filters_and_metadata(
    *,
    user_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    run_id: Optional[str] = None,
    actor_id: Optional[str] = None,
    input_metadata: Optional[Dict[str, Any]] = None,
    input_filters: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Construct (metadata_template, effective_query_filters) identical to the legacy helper
    `_build_filters_and_metadata` in [`main.py`](mem0/memory/main.py:91).

    Rules:
    - At least one of user_id / agent_id / run_id is required (raises Mem0ValidationError otherwise)
    - Returned metadata template contains provided session IDs + input_metadata
    - Returned filters contain session IDs + input_filters (+ resolved actor filter if provided)
    - actor_id precedence: explicit function arg > filters["actor_id"]

    Returns:
        (metadata_template, effective_filters)
    """
    base_metadata_template = deepcopy(input_metadata) if input_metadata else {}
    effective_query_filters = deepcopy(input_filters) if input_filters else {}

    session_ids_provided: List[str] = []
    if user_id:
        base_metadata_template["user_id"] = user_id
        effective_query_filters["user_id"] = user_id
        session_ids_provided.append("user_id")
    if agent_id:
        base_metadata_template["agent_id"] = agent_id
        effective_query_filters["agent_id"] = agent_id
        session_ids_provided.append("agent_id")
    if run_id:
        base_metadata_template["run_id"] = run_id
        effective_query_filters["run_id"] = run_id
        session_ids_provided.append("run_id")

    if not session_ids_provided:
        raise Mem0ValidationError(
            message="At least one of 'user_id', 'agent_id', or 'run_id' must be provided.",
            error_code="VALIDATION_001",
            details={"provided_ids": {"user_id": user_id, "agent_id": agent_id, "run_id": run_id}},
            suggestion="Provide at least one identifier to scope the memory operation."
        )

    resolved_actor_id = actor_id or effective_query_filters.get("actor_id")
    if resolved_actor_id:
        effective_query_filters["actor_id"] = resolved_actor_id

    return base_metadata_template, effective_query_filters


# ----------------------------
# Input Normalization
# ----------------------------

MessageInput = Union[str, Dict[str, Any], List[Dict[str, Any]]]

def normalize_messages_input(messages: MessageInput) -> List[Dict[str, Any]]:
    """
    Normalize accepted message input forms to list[dict]:

    Accepts:
        - str  -> converted to one 'user' message
        - dict -> wrapped in list
        - list[dict] -> returned as-is

    Raises:
        Mem0ValidationError on invalid type.

    Mirrors defensive checks performed in [`Memory.add()`](mem0/memory/main.py:308)
    and [`AsyncMemory.add()`](mem0/memory/main.py:1464).
    """
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    if isinstance(messages, dict):
        return [messages]
    if isinstance(messages, list):
        return messages
    raise Mem0ValidationError(
        message="messages must be str, dict, or list[dict]",
        error_code="VALIDATION_003",
        details={"provided_type": type(messages).__name__, "valid_types": ["str", "dict", "list[dict]"]},
        suggestion="Convert your input to a string, dictionary, or list of dictionaries."
    )


# ----------------------------
# Session Scope Validation
# ----------------------------

def ensure_session_scope_present(filters: Dict[str, Any]) -> None:
    """
    Validate that at least one session scoping key is present
    (user_id / agent_id / run_id). Raises ValueError otherwise.

    Used by get_all / search style endpoints before executing repository / vector operations.
    """
    if not any(k in filters for k in ("user_id", "agent_id", "run_id")):
        raise ValueError("At least one of 'user_id', 'agent_id', or 'run_id' must be specified.")


# ----------------------------
# Telemetry Wrapper
# ----------------------------

def telemetry_capture(
    event_name: str,
    context_obj: Any,
    properties: Optional[Dict[str, Any]] = None,
    *,
    capture_fn=capture_event,
) -> None:
    """
    Unified telemetry invocation with defensive error swallowing.

    Replaces scattered calls to [`capture_event`](mem0/memory/telemetry.py:1) wrapped in ad-hoc try/except.

    Args:
        event_name: telemetry event string
        context_obj: usually self (Memory or orchestrator instance)
        properties: optional dict payload
        capture_fn: injectable for testing/mocking
    """
    try:
        capture_fn(event_name, context_obj, properties or {})
    except Exception:
        # Intentionally silent: telemetry must never break primary logic
        pass


# ----------------------------
# Feature Flag Helper
# ----------------------------

def is_refactor_active() -> bool:
    """
    Convenience alias; central point for potential cascading logic
    (e.g., environment overrides or staged rollout percentages later).
    """
    return is_refactor_enabled()


# ----------------------------
# Async Utility
# ----------------------------

async def to_thread(func, *args, **kwargs):
    """
    Thin wrapper around asyncio.to_thread for readability and future central instrumentation.
    """
    return await asyncio.to_thread(func, *args, **kwargs)


__all__ = [
    "build_filters_and_metadata",
    "normalize_messages_input",
    "ensure_session_scope_present",
    "telemetry_capture",
    "is_refactor_active",
    "to_thread",
]

"""
HistoryService: Thin adapter over [`SQLiteManager`](mem0/memory/storage.py:10) to decouple
history persistence from monolithic memory logic.

Provides:
- add(memory_id, old_memory, new_memory, event, **kwargs)
- list(memory_id)
- reset()
- close()

This mirrors usage patterns in legacy methods:
[`_create_memory`](mem0/memory/main.py:1067),
[`_update_memory`](mem0/memory/main.py:1134),
[`_delete_memory`](mem0/memory/main.py:1188),
[`Memory.history`](mem0/memory/main.py:1054),
[`AsyncMemory.history`](mem0/memory/main.py:2107).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    # Local import (avoid circular during refactor)
    from mem0.memory.storage import SQLiteManager
except Exception:  # pragma: no cover
    SQLiteManager = None  # type: ignore


class HistoryService:
    def __init__(self, manager: SQLiteManager):
        """
        Wrap an existing [`SQLiteManager`](mem0/memory/storage.py:10) instance.
        """
        self._manager = manager

    # --- Write API ---

    def add(
        self,
        memory_id: str,
        old_memory: Optional[str],
        new_memory: Optional[str],
        event: str,
        *,
        created_at: Optional[str] = None,
        updated_at: Optional[str] = None,
        is_deleted: int = 0,
        actor_id: Optional[str] = None,
        role: Optional[str] = None,
    ) -> None:
        """
        Add history record (delegates to [`SQLiteManager.add_history`](mem0/memory/storage.py:126)).
        """
        self._manager.add_history(
            memory_id,
            old_memory,
            new_memory,
            event,
            created_at=created_at,
            updated_at=updated_at,
            is_deleted=is_deleted,
            actor_id=actor_id,
            role=role,
        )

    # --- Read API ---

    def list(self, memory_id: str) -> List[Dict[str, Any]]:
        """
        Retrieve ordered history for given memory id (delegates to [`SQLiteManager.get_history`](mem0/memory/storage.py:169)).
        """
        return self._manager.get_history(memory_id)

    # --- Maintenance ---

    def reset(self) -> None:
        """
        Reset history table (delegates to [`SQLiteManager.reset`](mem0/memory/storage.py:199)).
        """
        self._manager.reset()

    def close(self) -> None:
        """
        Close underlying connection.
        """
        if hasattr(self._manager, "close"):
            self._manager.close()

    # --- Accessor for direct manager methods (if needed) ---

    @property
    def raw(self) -> SQLiteManager:
        return self._manager


def create_history_service(db_path: str) -> HistoryService:
    """
    Factory creating new SQLiteManager then wrapping in HistoryService.
    """
    if SQLiteManager is None:
        raise RuntimeError("SQLiteManager unavailable; import may have failed.")
    manager = SQLiteManager(db_path)
    return HistoryService(manager)


__all__ = ["HistoryService", "create_history_service"]

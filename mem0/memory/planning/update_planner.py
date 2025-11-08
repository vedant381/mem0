"""
UpdatePlanner: derives memory modification actions (ADD / UPDATE / DELETE / NONE)
from newly extracted facts vs existing retrieved memories.

Extracted from legacy logic blocks:
- Planning prompt & LLM invocation: [`_add_to_vector_store`](mem0/memory/main.py:497-505)
- JSON parsing & action iteration: [`_add_to_vector_store`](mem0/memory/main.py:510-591)
- Async counterpart: [`AsyncMemory._add_to_vector_store`](mem0/memory/main.py:1518-1542, 1545-1626)

Responsibilities:
- Build update planning prompt using get_update_memory_messages()
- Invoke LLM expecting JSON object containing "memory" array
  Each entry shaped like: {"id": "<index>", "text": "<string>", "event": "ADD|UPDATE|DELETE|NONE", "old_memory": "..."}
- Handle UUID index remapping (legacy uses temporary integer mapping to prevent ID hallucinations)
  (Mapping will be performed by caller; planner only consumes normalized existing list.)
- Return structured list of MemoryAction dictionaries ready for repository application.

Interface:
    planner = UpdatePlanner(llm, custom_update_prompt=None)
    actions = planner.plan(existing_memories, new_facts)

Where:
    existing_memories: List[{"id": <temp index str>, "text": <str>}]
    new_facts: List[str]

Return:
    List[{
        "id": <temp index or None for new>,
        "text": <action text>,
        "event": "ADD"|"UPDATE"|"DELETE"|"NONE",
        "old_memory": <previous memory text or None>
    }]

Errors:
- Any LLM or JSON parsing error yields empty action list (legacy resilience).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from mem0.configs.prompts import get_update_memory_messages
from mem0.memory.utils import remove_code_blocks, extract_json

logger = logging.getLogger(__name__)


class UpdatePlanner:
    """
    Plans memory update actions based on new facts and existing memory candidates.
    """

    def __init__(self, llm, custom_update_prompt: Optional[str] = None):
        self.llm = llm
        self.custom_update_prompt = custom_update_prompt

    def _build_prompt(
        self,
        existing_memories: List[Dict[str, Any]],
        new_facts: List[str],
    ) -> str:
        """
        Build planning prompt (mirrors legacy get_update_memory_messages usage).
        """
        return get_update_memory_messages(
            existing_memories,
            new_facts,
            self.custom_update_prompt,
        )

    def plan(
        self,
        existing_memories: List[Dict[str, Any]],
        new_facts: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Produce memory actions list.

        existing_memories: [{"id": "<temp index>", "text": "<existing memory text>"}]
        new_facts: ["fact1", "fact2", ...]

        Returns: list[MemoryAction dict]
        """
        if not new_facts:
            # No new facts => no actions (legacy: skip LLM call)
            return []

        prompt = self._build_prompt(existing_memories, new_facts)

        try:
            response: str = self.llm.generate_response(
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
        except Exception as e:
            logger.error(f"LLM error during update planning: {e}")
            return []

        # Parse JSON
        try:
            if not response or not response.strip():
                logger.warning("Empty planning response from LLM; no actions derived.")
                return []
            response = remove_code_blocks(response)
            try:
                parsed = json.loads(response)
            except json.JSONDecodeError:
                # Attempt fenced JSON extraction
                extracted = extract_json(response)
                parsed = json.loads(extracted)
        except Exception as e:
            logger.error(f"Failed to parse update planning JSON: {e}")
            return []

        memory_actions_raw = parsed.get("memory", []) if isinstance(parsed, dict) else []
        actions: List[Dict[str, Any]] = []

        for entry in memory_actions_raw:
            if not isinstance(entry, dict):
                logger.debug(f"Skipping non-dict memory action entry: {entry}")
                continue

            event_type = entry.get("event")
            action_text = entry.get("text")
            temp_id = entry.get("id")
            old_memory = entry.get("old_memory")

            if not action_text and event_type != "DELETE":
                # For DELETE event, some models may still include prior memory without text; keep consistent
                logger.debug(f"Skipping action due to empty text field: {entry}")
                continue

            if event_type not in {"ADD", "UPDATE", "DELETE", "NONE"}:
                logger.debug(f"Skipping unsupported event type '{event_type}' in {entry}")
                continue

            actions.append(
                {
                    "id": temp_id,
                    "text": action_text or "",  # Normalize None -> ""
                    "event": event_type,
                    "old_memory": old_memory,
                }
            )

        return actions


__all__ = ["UpdatePlanner"]

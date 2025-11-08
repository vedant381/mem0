"""
FactExtractor: isolates fact retrieval logic taken from legacy monolith:

Sync path:
- prompt assembly & LLM call lines [`_add_to_vector_store`](mem0/memory/main.py:423)
  through JSON parsing lines [`_add_to_vector_store`](mem0/memory/main.py:442-457)

Async path mirrors the same: lines [`AsyncMemory._add_to_vector_store`](mem0/memory/main.py:1445-1475)

Responsibilities:
- Build system/user prompts (uses agent vs user memory extraction distinction).
- Invoke LLM with JSON response format when available.
- Robustly parse / sanitize model output:
    * strip code fences via remove_code_blocks()
    * attempt direct json.loads()
    * fallback to extract_json() helper when raw text contains fenced JSON
- Return list of fact strings (empty list if none or on recoverable errors).

Interface:
    extractor = FactExtractor(llm, custom_fact_prompt=None)
    facts = extractor.extract(messages, parsed_messages_str, is_agent_memory)

Inputs:
- messages: original structured messages (list[dict])
- parsed_messages_str: flattened conversation string (from parse_messages()) to embed in prompt
- is_agent_memory: bool selecting agent vs user memory extraction prompt
- custom_fact_prompt: optional override (system prompt) replacing role-based selection

Errors:
- Swallows JSON parsing issues, logs and returns empty list to preserve legacy behavior.

"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

from mem0.memory.utils import (
    extract_json,
    remove_code_blocks,
    get_fact_retrieval_messages,
)

logger = logging.getLogger(__name__)


class FactExtractor:
    """
    Fact extraction orchestrator separated from Memory class.
    """

    def __init__(self, llm, custom_fact_prompt: Optional[str] = None):
        self.llm = llm
        self.custom_fact_prompt = custom_fact_prompt

    def _build_prompts(self, parsed_messages: str, is_agent_memory: bool):
        """
        Return (system_prompt, user_prompt) replicating legacy branching:
        - custom prompt override if provided
        - else role-specific prompt via get_fact_retrieval_messages()
        """
        if self.custom_fact_prompt:
            system_prompt = self.custom_fact_prompt
            user_prompt = f"Input:\n{parsed_messages}"
        else:
            system_prompt, user_prompt = get_fact_retrieval_messages(parsed_messages, is_agent_memory)
        return system_prompt, user_prompt

    def extract(
        self,
        messages: List[dict],
        parsed_messages: str,
        is_agent_memory: bool,
    ) -> List[str]:
        """
        Perform fact extraction and return list of fact strings.
        """
        system_prompt, user_prompt = self._build_prompts(parsed_messages, is_agent_memory)

        try:
            response = self.llm.generate_response(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
        except Exception as e:
            logger.error(f"LLM error during fact retrieval: {e}")
            return []

        # Sanitize response, attempt parsing
        try:
            response = remove_code_blocks(response)
            if not response.strip():
                return []
            try:
                # Direct JSON parse
                facts = json.loads(response).get("facts", [])
            except json.JSONDecodeError:
                # Fallback: extract fenced JSON and parse
                extracted = extract_json(response)
                facts = json.loads(extracted).get("facts", [])
        except Exception as e:
            logger.error(f"Failed to parse facts JSON: {e}")
            facts = []

        # Defensive normalization: ensure list[str]
        normalized = []
        for item in facts:
            if isinstance(item, str):
                normalized.append(item)
            else:
                # Attempt to coerce simple dict/object with 'text'
                if isinstance(item, dict) and "text" in item and isinstance(item["text"], str):
                    normalized.append(item["text"])
                else:
                    logger.debug(f"Skipping non-string fact item: {item}")

        return normalized


__all__ = ["FactExtractor"]

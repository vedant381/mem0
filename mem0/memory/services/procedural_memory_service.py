"""
ProceduralMemoryService: encapsulates creation of procedural memories from a conversation.

Extracted from:
- Sync: [`_create_procedural_memory`](mem0/memory/main.py:1095)
- Async: [`AsyncMemory._create_procedural_memory`](mem0/memory/main.py:2153)

Public API:
    service = ProceduralMemoryService(embedder, llm)
    result = service.create_sync(messages, metadata, prompt, capture_cb)
    result = await service.create_async(messages, metadata, prompt, llm_override, capture_cb)

Responsibilities:
- Assemble prompting sequence (system prompt + conversation + user instruction).
- Invoke LLM (sync or async-to-thread).
- Clean code fences via remove_code_blocks()
- Validate metadata presence; inject memory_type
- Embed procedural summary and delegate storage via provided create_memory_fn callback.

Callbacks:
- create_memory_fn(text, embeddings_dict, metadata) -> memory_id
- capture_cb(event_name, memory_id, sync_type)

Errors:
- Propagates LLM exceptions (legacy behavior).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional

from mem0.configs.enums import MemoryType
from mem0.configs.prompts import PROCEDURAL_MEMORY_SYSTEM_PROMPT
from mem0.memory.utils import remove_code_blocks

logger = logging.getLogger(__name__)


class ProceduralMemoryService:
    def __init__(self, embedder, llm):
        self.embedder = embedder
        self.llm = llm

    # ---------- Core prompt assembly ----------

    def _build_messages(self, messages: List[Dict[str, Any]], prompt: Optional[str]) -> List[Dict[str, Any]]:
        return [
            {"role": "system", "content": prompt or PROCEDURAL_MEMORY_SYSTEM_PROMPT},
            *messages,
            {"role": "user", "content": "Create procedural memory of the above conversation."},
        ]

    # ---------- Sync creation ----------

    def create_sync(
        self,
        messages: List[Dict[str, Any]],
        metadata: Dict[str, Any],
        *,
        prompt: Optional[str],
        create_memory_fn: Callable[[str, Dict[str, Any], Dict[str, Any]], str],
        capture_cb: Callable[[str, str, Dict[str, Any]], None],
    ) -> Dict[str, Any]:
        if metadata is None:
            raise ValueError("Metadata cannot be done for procedural memory.")
        assembled = self._build_messages(messages, prompt)
        try:
            summary = self.llm.generate_response(messages=assembled)
            summary = remove_code_blocks(summary)
        except Exception as e:
            logger.error(f"Error generating procedural memory summary: {e}")
            raise

        metadata["memory_type"] = MemoryType.PROCEDURAL.value
        embeddings = self.embedder.embed(summary, memory_action="add")
        memory_id = create_memory_fn(summary, {summary: embeddings}, metadata)
        capture_cb("mem0._create_procedural_memory", memory_id, {"sync_type": "sync"})
        return {"results": [{"id": memory_id, "memory": summary, "event": "ADD"}]}

    # ---------- Async creation ----------

    async def create_async(
        self,
        messages: List[Dict[str, Any]],
        metadata: Dict[str, Any],
        *,
        prompt: Optional[str],
        llm_override: Any = None,
        create_memory_fn: Callable[[str, Dict[str, Any], Dict[str, Any]], asyncio.Future],
        capture_cb: Callable[[str, str, Dict[str, Any]], None],
    ) -> Dict[str, Any]:
        if metadata is None:
            raise ValueError("Metadata cannot be done for procedural memory.")
        assembled = self._build_messages(messages, prompt)

        try:
            if llm_override is not None:
                # LangChain-style message objects expected
                from langchain_core.messages.utils import convert_to_messages  # type: ignore
                lc_messages = convert_to_messages(assembled)
                response = await asyncio.to_thread(llm_override.invoke, input=lc_messages)
                summary = response.content
            else:
                summary = await asyncio.to_thread(self.llm.generate_response, messages=assembled)
                summary = remove_code_blocks(summary)
        except Exception as e:
            logger.error(f"Error generating procedural memory summary (async): {e}")
            raise

        metadata["memory_type"] = MemoryType.PROCEDURAL.value
        embeddings = await asyncio.to_thread(self.embedder.embed, summary, "add")
        memory_id = await create_memory_fn(summary, {summary: embeddings}, metadata)
        capture_cb("mem0._create_procedural_memory", memory_id, {"sync_type": "async"})
        return {"results": [{"id": memory_id, "memory": summary, "event": "ADD"}]}


__all__ = ["ProceduralMemoryService"]

"""
Orchestration layer for refactored memory pipeline (feature-flagged).

Provides high-level operations used by public API methods in [`Memory.add()`](mem0/memory/main.py:281)
and [`AsyncMemory.add()`](mem0/memory/main.py:1323) without altering signatures.

Classes:
- AddMemoryOrchestrator: end-to-end add flow (vision parsing -> fact extraction -> existing search -> update planning -> repository writes -> procedural memory path)
- SearchOrchestrator: search flow (filter processing -> vector search -> optional rerank -> graph search merge)

Integration Strategy:
Legacy main.py will:
    if is_refactor_enabled():
        orchestrator = AddMemoryOrchestrator(...)
        return orchestrator.run_sync(...)  # or await orchestrator.run_async(...)
    else:
        legacy path unchanged.

Graph support and telemetry kept external; orchestrator accepts callables for graph & telemetry to avoid tight coupling.

NOTE: UUID remapping for existing memories (legacy hallucination guard) handled here, not in UpdatePlanner.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Callable

from mem0.memory.flags.feature_flags import is_refactor_enabled
from mem0.memory.processors.metadata_builder import MetadataBuilder
from mem0.memory.processors.filter_processor import FilterProcessor
from mem0.memory.extraction.fact_extractor import FactExtractor
from mem0.memory.extraction.vision_parser import VisionParser
from mem0.memory.planning.update_planner import UpdatePlanner
from mem0.memory.repository.memory_repository import MemoryRepository
from mem0.memory.services.procedural_memory_service import ProceduralMemoryService

logger = logging.getLogger(__name__)


class AddMemoryOrchestrator:
    """
    Orchestrates memory addition (sync + async). Stateless apart from injected dependencies.
    """

    def __init__(
        self,
        *,
        repository: MemoryRepository,
        embedder,
        llm,
        reranker=None,
        metadata_builder: Optional[MetadataBuilder] = None,
        filter_processor: Optional[FilterProcessor] = None,
        fact_extractor: Optional[FactExtractor] = None,
        update_planner: Optional[UpdatePlanner] = None,
        vision_parser: Optional[VisionParser] = None,
        procedural_service: Optional[ProceduralMemoryService] = None,
        telemetry_cb: Optional[Callable[[str, Any, Dict[str, Any]], None]] = None,
        graph_add_fn: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        should_use_agent_memory_fn: Optional[Callable[[List[Dict[str, Any]], Dict[str, Any]], bool]] = None,
    ):
        self.repository = repository
        self.embedder = embedder
        self.llm = llm
        self.reranker = reranker
        self.metadata_builder = metadata_builder or MetadataBuilder()
        self.filter_processor = filter_processor or FilterProcessor()
        self.fact_extractor = fact_extractor or FactExtractor(llm)
        self.update_planner = update_planner or UpdatePlanner(llm)
        self.vision_parser = vision_parser or VisionParser()
        self.procedural_service = procedural_service or ProceduralMemoryService(embedder, llm)
        self.telemetry_cb = telemetry_cb
        self.graph_add_fn = graph_add_fn
        self.should_use_agent_memory_fn = should_use_agent_memory_fn

    # ---------- Public Orchestration (Sync) ----------

    def run_sync(
        self,
        messages: List[Dict[str, Any]],
        *,
        user_id: Optional[str],
        agent_id: Optional[str],
        run_id: Optional[str],
        metadata: Optional[Dict[str, Any]],
        infer: bool,
        memory_type: Optional[str],
        prompt: Optional[str],
    ) -> Dict[str, Any]:
        if not is_refactor_enabled():
            raise RuntimeError("Refactored path disabled by feature flag.")

        # Metadata & filters
        processed_metadata, effective_filters = self.metadata_builder.build(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            input_metadata=metadata,
        )

        # Procedural memory branch
        if agent_id and memory_type == "procedural_memory":
            result = self.procedural_service.create_sync(
                messages, processed_metadata, prompt=prompt,
                create_memory_fn=self.repository.create,
                capture_cb=self._telemetry
            )
            return result

        # Vision parsing if enabled (delegated to main caller; we assume messages already parsed or we parse blindly)
        messages = self.vision_parser.parse(messages)

        if not infer:
            # Raw insertion path
            returned = []
            for msg in messages:
                if msg.get("role") == "system":
                    continue
                meta = dict(processed_metadata)
                meta["role"] = msg.get("role")
                actor_name = msg.get("name")
                if actor_name:
                    meta["actor_id"] = actor_name
                mem_id = self.repository.create(msg["content"], meta, existing_embeddings=None, memory_action="add")
                returned.append(
                    {
                        "id": mem_id,
                        "memory": msg["content"],
                        "event": "ADD",
                        "actor_id": actor_name if actor_name else None,
                        "role": msg.get("role"),
                    }
                )
            self._telemetry("mem0.add", {"version": "refactor", "sync_type": "sync"})
            return {"results": returned}

        # Fact extraction
        parsed_str = self._parse_messages(messages)
        is_agent_memory = (
            self.should_use_agent_memory_fn(messages, processed_metadata)
            if self.should_use_agent_memory_fn
            else bool(agent_id) and any(m.get("role") == "assistant" for m in messages)
        )
        new_facts = self.fact_extractor.extract(messages, parsed_str, is_agent_memory=is_agent_memory)

        # Existing memory retrieval per fact
        retrieved_old = []
        new_embeddings_map = {}
        search_filters = {k: v for k, v in effective_filters.items() if k in ("user_id", "agent_id", "run_id")}
        for fact in new_facts:
            emb = self.embedder.embed(fact, "add")
            new_embeddings_map[fact] = emb
            existing = self.repository.search(fact, search_filters, limit=5, threshold=None)
            for mem in existing:
                retrieved_old.append({"id": mem["id"], "text": mem["memory"]})

        # Deduplicate
        dedup = {}
        for item in retrieved_old:
            dedup[item["id"]] = item
        existing_mem_list = list(dedup.values())

        # Temporary remapping
        temp_map = {}
        for idx, item in enumerate(existing_mem_list):
            temp_map[str(idx)] = item["id"]
            existing_mem_list[idx]["id"] = str(idx)

        # Plan actions
        actions = self.update_planner.plan(existing_mem_list, new_facts)

        returned = []
        for action in actions:
            try:
                if action["event"] == "ADD":
                    mem_id = self.repository.create(
                        action["text"],
                        metadata=processed_metadata.copy(),
                        existing_embeddings=new_embeddings_map,
                        memory_action="add",
                    )
                    returned.append({"id": mem_id, "memory": action["text"], "event": "ADD"})
                elif action["event"] == "UPDATE":
                    original_uuid = temp_map.get(action["id"])
                    self.repository.update(
                        original_uuid,
                        action["text"],
                        metadata=processed_metadata.copy(),
                        existing_embeddings=new_embeddings_map,
                        memory_action="update",
                    )
                    returned.append(
                        {
                            "id": original_uuid,
                            "memory": action["text"],
                            "event": "UPDATE",
                            "previous_memory": action.get("old_memory"),
                        }
                    )
                elif action["event"] == "DELETE":
                    original_uuid = temp_map.get(action["id"])
                    self.repository.delete(original_uuid)
                    returned.append({"id": original_uuid, "memory": action["text"], "event": "DELETE"})
                elif action["event"] == "NONE":
                    # Session ID propagation (legacy logic)
                    original_uuid = temp_map.get(action["id"])
                    if original_uuid and (processed_metadata.get("agent_id") or processed_metadata.get("run_id")):
                        existing_payload = self.repository.get(original_uuid)
                        if existing_payload:
                            new_meta = existing_payload.copy()
                            if processed_metadata.get("agent_id"):
                                new_meta["agent_id"] = processed_metadata["agent_id"]
                            if processed_metadata.get("run_id"):
                                new_meta["run_id"] = processed_metadata["run_id"]
                            # Reuse update for metadata-only change (embeddings unchanged)
                            self.repository.update(
                                original_uuid,
                                existing_payload["memory"],
                                metadata=new_meta,
                                existing_embeddings={existing_payload["memory"]: new_embeddings_map.get(existing_payload["memory"], emb)},
                                memory_action="update",
                            )
            except Exception as e:
                logger.error(f"Error applying action {action}: {e}")

        # Graph integration (optional)
        relations = []
        if self.graph_add_fn:
            text_blob = "\n".join([m["content"] for m in messages if m.get("role") != "system"])
            try:
                relations = self.graph_add_fn(text_blob, effective_filters)
            except Exception as e:
                logger.warning(f"Graph add failed: {e}")

        self._telemetry("mem0.add", {"version": "refactor", "sync_type": "sync"})
        if relations:
            return {"results": returned, "relations": relations}
        return {"results": returned}

    # ---------- Public Orchestration (Async) ----------

    async def run_async(
        self,
        messages: List[Dict[str, Any]],
        *,
        user_id: Optional[str],
        agent_id: Optional[str],
        run_id: Optional[str],
        metadata: Optional[Dict[str, Any]],
        infer: bool,
        memory_type: Optional[str],
        prompt: Optional[str],
        llm_override=None,
    ) -> Dict[str, Any]:
        if not is_refactor_enabled():
            raise RuntimeError("Refactored path disabled by feature flag.")

        processed_metadata, effective_filters = self.metadata_builder.build(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            input_metadata=metadata,
        )

        if agent_id and memory_type == "procedural_memory":
            result = await self.procedural_service.create_async(
                messages,
                processed_metadata,
                prompt=prompt,
                llm_override=llm_override,
                create_memory_fn=lambda text, emb_map, meta: asyncio.to_thread(
                    self.repository.create, text, meta, emb_map, "add"
                ),
                capture_cb=self._telemetry,
            )
            return result

        messages = self.vision_parser.parse(messages)

        if not infer:
            returned = []
            for msg in messages:
                if msg.get("role") == "system":
                    continue
                meta = dict(processed_metadata)
                meta["role"] = msg.get("role")
                actor_name = msg.get("name")
                if actor_name:
                    meta["actor_id"] = actor_name
                mem_id = await asyncio.to_thread(
                    self.repository.create, msg["content"], meta, None, "add"
                )
                returned.append(
                    {
                        "id": mem_id,
                        "memory": msg["content"],
                        "event": "ADD",
                        "actor_id": actor_name if actor_name else None,
                        "role": msg.get("role"),
                    }
                )
            self._telemetry("mem0.add", {"version": "refactor", "sync_type": "async"})
            return {"results": returned}

        parsed_str = self._parse_messages(messages)
        is_agent_memory = (
            self.should_use_agent_memory_fn(messages, processed_metadata)
            if self.should_use_agent_memory_fn
            else bool(agent_id) and any(m.get("role") == "assistant" for m in messages)
        )
        new_facts = self.fact_extractor.extract(messages, parsed_str, is_agent_memory=is_agent_memory)

        retrieved_old = []
        new_embeddings_map = {}
        search_filters = {k: v for k, v in effective_filters.items() if k in ("user_id", "agent_id", "run_id")}

        async def process_fact(fact: str):
            emb = await asyncio.to_thread(self.embedder.embed, fact, "add")
            new_embeddings_map[fact] = emb
            existing = await asyncio.to_thread(self.repository.search, fact, search_filters, 5, None)
            return [{"id": mem["id"], "text": mem["memory"]} for mem in existing]

        tasks = [process_fact(f) for f in new_facts]
        for groups in await asyncio.gather(*tasks):
            retrieved_old.extend(groups)

        dedup = {item["id"]: item for item in retrieved_old}
        existing_mem_list = list(dedup.values())
        temp_map = {}
        for idx, item in enumerate(existing_mem_list):
            temp_map[str(idx)] = item["id"]
            existing_mem_list[idx]["id"] = str(idx)

        actions = self.update_planner.plan(existing_mem_list, new_facts)

        returned = []
        for action in actions:
            try:
                if action["event"] == "ADD":
                    mem_id = await asyncio.to_thread(
                        self.repository.create, action["text"], processed_metadata.copy(), new_embeddings_map, "add"
                    )
                    returned.append({"id": mem_id, "memory": action["text"], "event": "ADD"})
                elif action["event"] == "UPDATE":
                    original_uuid = temp_map.get(action["id"])
                    await asyncio.to_thread(
                        self.repository.update,
                        original_uuid,
                        action["text"],
                        processed_metadata.copy(),
                        new_embeddings_map,
                        "update",
                    )
                    returned.append(
                        {
                            "id": original_uuid,
                            "memory": action["text"],
                            "event": "UPDATE",
                            "previous_memory": action.get("old_memory"),
                        }
                    )
                elif action["event"] == "DELETE":
                    original_uuid = temp_map.get(action["id"])
                    await asyncio.to_thread(self.repository.delete, original_uuid)
                    returned.append({"id": original_uuid, "memory": action["text"], "event": "DELETE"})
                elif action["event"] == "NONE":
                    original_uuid = temp_map.get(action["id"])
                    if original_uuid and (processed_metadata.get("agent_id") or processed_metadata.get("run_id")):
                        existing_payload = await asyncio.to_thread(self.repository.get, original_uuid)
                        if existing_payload:
                            new_meta = existing_payload.copy()
                            if processed_metadata.get("agent_id"):
                                new_meta["agent_id"] = processed_metadata["agent_id"]
                            if processed_metadata.get("run_id"):
                                new_meta["run_id"] = processed_metadata["run_id"]
                            await asyncio.to_thread(
                                self.repository.update,
                                original_uuid,
                                existing_payload["memory"],
                                new_meta,
                                {existing_payload["memory"]: new_embeddings_map.get(existing_payload["memory"])},
                                "update",
                            )
            except Exception as e:
                logger.error(f"Error applying async action {action}: {e}")

        relations = []
        if self.graph_add_fn:
            text_blob = "\n".join([m["content"] for m in messages if m.get("role") != "system"])
            try:
                relations = await asyncio.to_thread(self.graph_add_fn, text_blob, effective_filters)
            except Exception as e:
                logger.warning(f"Graph add failed (async): {e}")

        self._telemetry("mem0.add", {"version": "refactor", "sync_type": "async"})
        if relations:
            return {"results": returned, "relations": relations}
        return {"results": returned}

    # ---------- Utils ----------

    def _telemetry(self, event_name: str, properties: Dict[str, Any]):
        if self.telemetry_cb:
            try:
                self.telemetry_cb(event_name, self, properties)
            except Exception as e:
                logger.debug(f"Telemetry callback failed: {e}")

    @staticmethod
    def _parse_messages(messages: List[Dict[str, Any]]) -> str:
        # Lightweight inline parse (avoid importing original parse_messages to reduce coupling)
        result = []
        for msg in messages:
            role = msg.get("role")
            if role in {"system", "user", "assistant"}:
                result.append(f"{role}: {msg.get('content')}")
        return "\n".join(result)


class SearchOrchestrator:
    """
    Orchestrates memory search including advanced filter processing and optional reranker.
    """

    def __init__(
        self,
        *,
        repository: MemoryRepository,
        embedder,
        reranker=None,
        filter_processor: Optional[FilterProcessor] = None,
        metadata_builder: Optional[MetadataBuilder] = None,
        telemetry_cb: Optional[Callable[[str, Any, Dict[str, Any]], None]] = None,
        graph_search_fn: Optional[Callable[[str, Dict[str, Any], int], Any]] = None,
    ):
        self.repository = repository
        self.embedder = embedder
        self.reranker = reranker
        self.filter_processor = filter_processor or FilterProcessor()
        self.metadata_builder = metadata_builder or MetadataBuilder()
        self.telemetry_cb = telemetry_cb
        self.graph_search_fn = graph_search_fn

    def search_sync(
        self,
        query: str,
        *,
        user_id: Optional[str],
        agent_id: Optional[str],
        run_id: Optional[str],
        filters: Optional[Dict[str, Any]],
        limit: int,
        threshold: Optional[float],
        enable_rerank: bool,
    ) -> Dict[str, Any]:
        if not is_refactor_enabled():
            raise RuntimeError("Refactored path disabled by feature flag.")
        _, effective_filters = self.metadata_builder.build(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            input_filters=filters,
        )
        if filters and self.filter_processor.has_advanced(filters):
            processed = self.filter_processor.process(filters)
            # Remove raw logical operator keys (AND/OR/NOT) from effective_filters to avoid
            # passing them to vector store equality matching which would cause zero results.
            for logical_key in ["AND", "OR", "NOT"]:
                if logical_key in effective_filters:
                    effective_filters.pop(logical_key)
            effective_filters.update(processed)
        elif filters:
            effective_filters.update(filters)

        memories = self.repository.search(query, effective_filters, limit, threshold)

        if enable_rerank and self.reranker and memories:
            try:
                memories = self.reranker.rerank(query, memories, limit)
            except Exception as e:
                logger.warning(f"Reranking failed: {e}")

        relations = []
        if self.graph_search_fn:
            try:
                relations = self.graph_search_fn(query, effective_filters, limit)
            except Exception as e:
                logger.debug(f"Graph search failed: {e}")

        self._telemetry("mem0.search", {"version": "refactor"})
        if relations:
            return {"results": memories, "relations": relations}
        return {"results": memories}

    async def search_async(
        self,
        query: str,
        *,
        user_id: Optional[str],
        agent_id: Optional[str],
        run_id: Optional[str],
        filters: Optional[Dict[str, Any]],
        limit: int,
        threshold: Optional[float],
        enable_rerank: bool,
    ) -> Dict[str, Any]:
        if not is_refactor_enabled():
            raise RuntimeError("Refactored path disabled by feature flag.")
        _, effective_filters = self.metadata_builder.build(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            input_filters=filters,
        )
        if filters and self.filter_processor.has_advanced(filters):
            processed = self.filter_processor.process(filters)
            for logical_key in ["AND", "OR", "NOT"]:
                if logical_key in effective_filters:
                    effective_filters.pop(logical_key)
            effective_filters.update(processed)
        elif filters:
            effective_filters.update(filters)

        memories = await asyncio.to_thread(
            self.repository.search, query, effective_filters, limit, threshold
        )

        if enable_rerank and self.reranker and memories:
            try:
                memories = await asyncio.to_thread(self.reranker.rerank, query, memories, limit)
            except Exception as e:
                logger.warning(f"Async reranking failed: {e}")

        relations = []
        if self.graph_search_fn:
            try:
                relations = await asyncio.to_thread(self.graph_search_fn, query, effective_filters, limit)
            except Exception as e:
                logger.debug(f"Async graph search failed: {e}")

        self._telemetry("mem0.search", {"version": "refactor"})
        if relations:
            return {"results": memories, "relations": relations}
        return {"results": memories}

    def _telemetry(self, event: str, properties: Dict[str, Any]):
        if self.telemetry_cb:
            try:
                self.telemetry_cb(event, self, properties)
            except Exception as e:
                logger.debug(f"Telemetry callback failed: {e}")


__all__ = ["AddMemoryOrchestrator", "SearchOrchestrator"]

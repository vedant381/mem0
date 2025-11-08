# Mem0 Memory Subsystem Refactor Architecture

## Overview

The refactor decomposes monolithic logic from [`main.py`](mem0/memory/main.py:1) (previously >2000 LOC tightly coupling extraction, planning, storage) into cohesive modules under `mem0/memory/` governed by the feature flag [`is_refactor_enabled()`](mem0/memory/flags/feature_flags.py:5). Public APIs (`[`Memory.add()`](mem0/memory/main.py:308) / [`AsyncMemory.add()`](mem0/memory/main.py:1464) / CRUD / search) preserve signatures and return shapes for parity.

## Layered Structure

1. Orchestration  
   - [`AddMemoryOrchestrator`](mem0/memory/core/orchestration.py:42)  
   - [`SearchOrchestrator`](mem0/memory/core/orchestration.py:422)  
   Purpose: High-level flows (vision parsing → fact extraction → search & match → update planning → repository writes; metadata building & advanced filters → search → optional rerank → graph merge). Stateless except injected dependencies.

2. Processing / Extraction / Planning  
   - Metadata builder (original helper in monolith, currently internal to orchestrator; TODO: extract if needed)  
   - [`VisionParser`](mem0/memory/extraction/vision_parser.py:1) (image / multimodal normalization)  
   - [`FactExtractor`](mem0/memory/extraction/fact_extractor.py:49) (LLM prompt + robust JSON parsing)  
   - [`UpdatePlanner`](mem0/memory/planning/update_planner.py:50) (ADD / UPDATE / DELETE / NONE decision derivation)  
   - [`FilterProcessor`](mem0/memory/processors/filter_processor.py:52) (logical/comparison metadata filter normalization)

3. Persistence  
   - [`MemoryRepository`](mem0/memory/repository/memory_repository.py:41) encapsulates vector store + history DB operations: create, update, delete, list, search, reset, formatting. Removes duplicated formatting code from legacy: `_create_memory`, `_update_memory`, `_delete_memory`, `_get_all_from_vector_store`, `_search_vector_store` in [`main.py`](mem0/memory/main.py:1173).

4. Services  
   - [`ProceduralMemoryService`](mem0/memory/services/procedural_memory_service.py:1) isolates procedural summary generation logic extracted from [`_create_procedural_memory`](mem0/memory/main.py:1201) + async variant.

5. Models  
   - [`memory_models.py`](mem0/memory/models/memory_models.py:1) defines `MemoryRecord`, `MemoryAction`, `RetrievedFact`, `ActionPlan` for typed validation & test assertions (optional in public responses; internal scaffold only).

6. Core Helpers  
   - [`helpers.py`](mem0/memory/core/helpers.py:1) provides shared utilities: `build_filters_and_metadata`, `normalize_messages_input`, session scope validation, telemetry wrapper, feature flag alias, async `to_thread()` wrapper. Reduces divergence in sync/async APIs.

7. Telemetry  
   - Current direct calls via [`capture_event`](mem0/memory/telemetry.py:1) remain in both legacy and refactored paths. Planned centralization to reduce noise and ensure consistent property mapping (see Roadmap).

8. Graph Integration  
   - Dependency inversion: orchestrators accept injected `graph_add_fn` / `graph_search_fn`, preserving optional graph support without coupling repository to graph store.

## Feature Flag Strategy

- Flag: `MEM0_REFACTOR_ENABLE` read by [`is_refactor_enabled()`](mem0/memory/flags/feature_flags.py:5).  
- Conditional creation of repository/orchestrators in constructor of [`Memory`](mem0/memory/main.py:230) and [`AsyncMemory`](mem0/memory/main.py:1387).  
- Branches wrap each public method: if flag set AND orchestrators exist → refactored path; else legacy implementation untouched.

This allows:
- Incremental adoption
- Regression parity testing (A/B)
- Safe rollback by disabling flag

## Execution Flow (Refactored Path)

### Add (Sync)

[`Memory.add()`](mem0/memory/main.py:308) → feature flag check → normalize messages (via `normalize_messages_input`) → [`AddMemoryOrchestrator.run_sync()`](mem0/memory/core/orchestration.py:80):

1. Metadata + scoped filters build (session IDs)  
2. Procedural branch? → service handles LLM + embeddings + repository.create  
3. Vision parse (if enabled)  
4. If `infer=False`: raw loop inserts each message with role/actor enrichment  
5. Else: fact extraction (`FactExtractor.extract`)  
6. For each fact: embeddings + repository.search for existing matches  
7. Deduplicate & integer ID remap (UUID hallucination guard)  
8. Update planning (`UpdatePlanner.plan`)  
9. Apply actions via repository CRUD  
10. Optional session propagation on `NONE` actions (legacy parity)  
11. Optional graph add + telemetry

### Search (Sync)

[`Memory.search()`](mem0/memory/main.py:816) → orchestrator [`SearchOrchestrator.search_sync()`](mem0/memory/core/orchestration.py:446):
1. Metadata + filters build
2. Advanced filter detection / normalization via `FilterProcessor`
3. Repository.search (embeddings inside repository)
4. Optional rerank
5. Optional graph search merge
6. Telemetry event

### Async Variants

Equivalent semantics with thread offloading (`asyncio.to_thread`) inside orchestrator (`run_async` / `search_async`) and repository usage.

## Advanced Metadata Filtering

Operators: eq, ne, gt, gte, lt, lte, in, nin, contains, icontains, wildcard `"*"`, logical AND / OR / NOT groups. Normalization produces canonical dict with `$or` / `$not` arrays ready for vector store adapters (implementation-specific translation left to store backends).

Parser logic centralized in [`FilterProcessor.process()`](mem0/memory/processors/filter_processor.py:81) reducing duplication between sync/async code.

## Parity & Compatibility

Return shapes:
- Add: `{"results": [{id, memory, event, ...}], "relations": [...]?}`  
- Search: `{"results": [{id, memory, score, ...}], "relations": [...]?}`  
- Get/Get_all/Delete/Delete_all/Update/Reset: same message formats as legacy paths.  
- History remains direct DB call (unchanged).  

All optional metadata fields preserved; additional payload keys grouped under `metadata` key identical to legacy formatting.

## Error Handling

- Fact & planning JSON parse errors: logged; produce empty list / skip actions (legacy resilience).  
- Repository raises ValueError for invalid IDs during update/delete (mirrors legacy).  
- Telemetry failures swallowed via helper wrapper (planned centralization).  

## Testing Strategy

1. Unit Tests (New Modules)  
   - Orchestrators: deterministic behavior by injecting mock LLM & embedder (fact extraction returns stub facts; update planner returns stub actions).  
   - Repository: CRUD and search with mock vector store & in-memory history DB.  
   - FilterProcessor: operator combinations & error cases.  
   - UpdatePlanner: prompt assembly + JSON parsing branches.

2. Regression (Parity)  
   - Fixture sets of conversations exercised with flag OFF then ON comparing:
     - Added memories list (ignoring ordering where non-deterministic)  
     - Search results subset equality (score tolerance)  
   - Procedural memory summary content sanity (non-empty; metadata flag).  

3. Performance Benchmarks  
   - Measure median latency (N=100) for add/search (short messages) legacy vs refactor (flag ON). Acceptable delta: <=10% baseline unless improved.

## Telemetry Centralization (Planned)

Introduce `telemetry_capture()` facade (already provided in [`helpers.py`](mem0/memory/core/helpers.py:1)):
- Replace direct `capture_event` in orchestrators & legacy paths
- Standard property schema: `{operation, version, sync_type, advanced_filters?, filter_keys, session_scope}`  
- Future: batched emission or async queue to reduce hot path overhead.

## Migration Steps (Checklist Mapping)

- Step 1 (utilities consolidation) → Done: helpers module added; further replacement of remaining local helper calls completed.  
- Step 2 (CRUD repository integration) → Completed (sync + async).  
- Step 3 (Extractor + Planner reuse in legacy update) → Pending (optional if legacy branch kept until flag removal). Plan: refactor `_add_to_vector_store` to delegate planning/update CRUD to repository; minimize duplication before flag removal.  
- Step 4 (Sync/Async duplication removal) → Pending; unify message normalization, metadata building by complete adoption of helper functions and repository path under flag.  

## Removal Criteria for Feature Flag

Remove `MEM0_REFACTOR_ENABLE` once:
1. Unit + regression tests green
2. Latency delta within tolerance or improved
3. No format discrepancies in key endpoints (add/search/get/list/update/delete/reset)
4. Graph integration stable in refactored path
5. Telemetry schema unified

## Future Enhancements

- Caching layer atop repository.search for high-frequency queries.
- Embedding batching for multi-fact extraction to reduce repeated model invocations.
- Optional streaming API for add returning intermediate actions.
- Pluggable scoring & evaluation instrumentation for memory actions.

## Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Divergent metadata building | Single `build_filters_and_metadata` helper |
| Silent telemetry failure hides regressions | Structured telemetry wrapper + post-benchmark validation |
| Reranker incompatibility with new formatting | Maintained identical item dict keys (`memory`, `id`, `score`) |
| Complex filter expansion affecting vector store performance | Preserve simple passthrough when no advanced operators; document adapter optimization |

## Contributing Notes

When adding new memory-related behavior:
- Avoid extending monolith; create processor/service/orchestrator as appropriate.
- Keep repository strictly persistence-focused (no LLM or planning).
- Ensure public API stability or version bump with MIGRATION_GUIDE updates.
- Add test coverage (unit + regression) under `tests/` following existing patterns.

## Quick Reference

| Concern | Location |
|---------|---------|
| Add sync orchestrator | [`AddMemoryOrchestrator.run_sync()`](mem0/memory/core/orchestration.py:80) |
| Add async orchestrator | [`AddMemoryOrchestrator.run_async()`](mem0/memory/core/orchestration.py:244) |
| Search sync orchestrator | [`SearchOrchestrator.search_sync()`](mem0/memory/core/orchestration.py:446) |
| Search async orchestrator | [`SearchOrchestrator.search_async()`](mem0/memory/core/orchestration.py:492) |
| Repository create | [`MemoryRepository.create()`](mem0/memory/repository/memory_repository.py:93) |
| Repository search | [`MemoryRepository.search()`](mem0/memory/repository/memory_repository.py:209) |
| Advanced filters | [`FilterProcessor.process()`](mem0/memory/processors/filter_processor.py:81) |
| Fact extraction | [`FactExtractor.extract()`](mem0/memory/extraction/fact_extractor.py:71) |
| Update planning | [`UpdatePlanner.plan()`](mem0/memory/planning/update_planner.py:73) |
| Helpers metadata build | [`build_filters_and_metadata()`](mem0/memory/core/helpers.py:22) |

## Conclusion

The refactored architecture improves modularity, testability, and future extensibility while preserving external behavior. Remaining tasks focus on telemetry consolidation, duplication elimination, comprehensive testing, and performance validation prior to flag removal.

"""
FilterProcessor: Extracted advanced metadata filtering logic from monolithic methods
[`Memory._process_metadata_filters`](mem0/memory/main.py:850) / [`Memory._has_advanced_operators`](mem0/memory/main.py:919)
and async counterparts
[`AsyncMemory._process_metadata_filters`](mem0/memory/main.py:1898) / [`AsyncMemory._has_advanced_operators`](mem0/memory/main.py:1967).

Purpose:
- Detect presence of advanced logical / comparison / wildcard operators.
- Normalize user-provided filter specification into an internal canonical dict
  understood by vector store adapters (common keys: direct equality, operator dicts,
  logical groups stored under $or / $not lists).

Supported operators (mirrors legacy behavior):
- Logical: AND, OR, NOT
- Comparison: eq, ne, gt, gte, lt, lte
- Membership: in, nin
- Text: contains, icontains
- Wildcard: value == "*"

Usage:
    processor = FilterProcessor()
    if processor.has_advanced(filters):
        effective_filters.update(processor.process(filters))
    else:
        effective_filters.update(filters)

Design Notes:
- Processing is pure & sync; async code can reuse directly.
- Validation errors raise ValueError just like legacy path.
"""

from __future__ import annotations
from typing import Any, Dict, List


_OPERATOR_MAP = {
    "eq": "eq",
    "ne": "ne",
    "gt": "gt",
    "gte": "gte",
    "lt": "lt",
    "lte": "lte",
    "in": "in",
    "nin": "nin",
    "contains": "contains",
    "icontains": "icontains",
}

_LOGICAL_KEYS = {"AND", "OR", "NOT"}


class FilterProcessor:
    """
    Advanced metadata filter normalization.
    """

    def has_advanced(self, filters: Any) -> bool:
        """
        Detect if filters contain any advanced constructs (logical operators, comparison operator dicts,
        or wildcard values) replicating logic of
        [`Memory._has_advanced_operators`](mem0/memory/main.py:919) /
        [`AsyncMemory._has_advanced_operators`](mem0/memory/main.py:1967).
        """
        if not isinstance(filters, dict):
            return False

        for key, value in filters.items():
            if key in _LOGICAL_KEYS:
                return True
            if isinstance(value, dict):
                for op in value.keys():
                    if op in _OPERATOR_MAP:
                        return True
            if value == "*":
                return True
        return False

    # Public alias to mirror intuitive naming
    has_advanced_operators = has_advanced

    def process(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Transform a user-specified advanced filter dict into canonical internal representation.

        Mirrors logic from
        [`Memory._process_metadata_filters`](mem0/memory/main.py:850) and
        [`AsyncMemory._process_metadata_filters`](mem0/memory/main.py:1898).

        Returns:
            Dict[str, Any]: normalized filters (may include $or, $not arrays)
        """
        if not isinstance(filters, dict):
            raise ValueError("Filters must be a dict for advanced processing.")

        processed: Dict[str, Any] = {}

        def process_condition(key: str, condition: Any) -> Dict[str, Any]:
            # Simple equality or wildcard
            if not isinstance(condition, dict):
                if condition == "*":
                    return {key: "*"}
                return {key: condition}
    
            # Advanced operators dict
            # Special handling: pure {"eq": value} should flatten to direct equality {key: value}
            # to preserve legacy equality semantics and support simple vector store implementations (e.g. tests)
            if set(condition.keys()) == {"eq"}:
                return {key: condition["eq"]}
    
            result: Dict[str, Any] = {}
            for operator, val in condition.items():
                if operator in _OPERATOR_MAP:
                    if operator == "eq":
                        # If mixed operators (eq + others) we keep structured form for downstream stores
                        result[key] = val if len(condition) == 1 else { _OPERATOR_MAP[operator]: val }
                    else:
                        # Preserve operator names inside nested dict for non-equality
                        existing = result.get(key, {})
                        if isinstance(existing, dict):
                            existing[_OPERATOR_MAP[operator]] = val
                            result[key] = existing
                        else:
                            result[key] = { _OPERATOR_MAP[operator]: val }
                else:
                    raise ValueError(f"Unsupported metadata filter operator: {operator}")
            return result

        for key, value in filters.items():
            if key == "AND":
                if not isinstance(value, list):
                    raise ValueError("AND operator requires a list of conditions")
                for cond in value:
                    if not isinstance(cond, dict):
                        raise ValueError("Each AND condition must be a dict")
                    for sub_key, sub_val in cond.items():
                        processed.update(process_condition(sub_key, sub_val))

            elif key == "OR":
                if not isinstance(value, list) or not value:
                    raise ValueError("OR operator requires a non-empty list of conditions")
                processed.setdefault("$or", [])
                for cond in value:
                    if not isinstance(cond, dict):
                        raise ValueError("Each OR condition must be a dict")
                    or_condition: Dict[str, Any] = {}
                    for sub_key, sub_val in cond.items():
                        or_condition.update(process_condition(sub_key, sub_val))
                    processed["$or"].append(or_condition)

            elif key == "NOT":
                if not isinstance(value, list) or not value:
                    raise ValueError("NOT operator requires a non-empty list of conditions")
                processed.setdefault("$not", [])
                for cond in value:
                    if not isinstance(cond, dict):
                        raise ValueError("Each NOT condition must be a dict")
                    not_condition: Dict[str, Any] = {}
                    for sub_key, sub_val in cond.items():
                        not_condition.update(process_condition(sub_key, sub_val))
                    processed["$not"].append(not_condition)

            else:
                processed.update(process_condition(key, value))

        return processed

    # Convenience combined method
    def process_if_advanced(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Returns processed filters only if advanced operators are detected;
        otherwise returns original filters unmodified.
        """
        if self.has_advanced(filters):
            return self.process(filters)
        return filters


__all__ = ["FilterProcessor"]

import json
from typing import List, Dict, Any
from unittest.mock import MagicMock
import pytest

# Target under test: FactExtractor [extract()](mem0/memory/extraction/fact_extractor.py:71)
from mem0.memory.extraction.fact_extractor import FactExtractor

# -----------------------------
# Stub LLM implementations
# -----------------------------

class StubLLMValid:
    """Returns valid JSON with facts list."""
    def generate_response(self, messages: List[Dict[str, Any]], response_format=None):
        # Distinguish fact extraction prompt pattern (system+user)
        if response_format and response_format.get("type") == "json_object":
            return json.dumps({"facts": ["User likes Python", "Works at Acme Corp"]})
        return "Plain text"

class StubLLMEmpty:
    """Returns empty / whitespace response -> expect [] facts."""
    def generate_response(self, messages, response_format=None):
        return "   "

class StubLLMInvalidJSON:
    """Returns malformed JSON with fenced code to trigger fallback extract_json then fail gracefully."""
    def generate_response(self, messages, response_format=None):
        return "```json\n{ invalid\n```"

class StubLLMMixedTypes:
    """Returns mixed types (strings + dict objects) for normalization path."""
    def generate_response(self, messages, response_format=None):
        return json.dumps({"facts": ["Pure string", {"text": "Dict text field"}, 123, {"no_text": "x"}]})

# -----------------------------
# Helpers
# -----------------------------

def make_messages():
    return [
        {"role": "user", "content": "I work at Acme Corp."},
        {"role": "assistant", "content": "Great, noted you like Python."},
    ]

# -----------------------------
# Tests
# -----------------------------

def test_fact_extractor_valid_json():
    extractor = FactExtractor(StubLLMValid())
    facts = extractor.extract(make_messages(), "user: I work at Acme Corp.\nassistant: Great, noted you like Python.", is_agent_memory=False)
    assert facts == ["User likes Python", "Works at Acme Corp"]

def test_fact_extractor_empty_response():
    extractor = FactExtractor(StubLLMEmpty())
    facts = extractor.extract(make_messages(), "parsed", is_agent_memory=False)
    assert facts == []

def test_fact_extractor_invalid_json_returns_empty():
    extractor = FactExtractor(StubLLMInvalidJSON())
    facts = extractor.extract(make_messages(), "parsed", is_agent_memory=True)
    # Malformed JSON should yield empty facts list per resilience contract
    assert facts == []

def test_fact_extractor_mixed_types_normalization():
    extractor = FactExtractor(StubLLMMixedTypes())
    facts = extractor.extract(make_messages(), "parsed", is_agent_memory=False)
    # Only string + dict with 'text' retained
    assert facts == ["Pure string", "Dict text field"]

def test_fact_extractor_agent_memory_prompt_switch():
    # We cannot directly inspect internal prompt, but we can simulate by swapping llm stub and
    # verifying generate_response called with expected structure (system + user messages).
    llm = MagicMock()
    llm.generate_response.return_value = json.dumps({"facts": []})
    extractor = FactExtractor(llm)
    extractor.extract(make_messages(), "parsed", is_agent_memory=True)
    # Ensure system+user messages passed
    passed_messages = llm.generate_response.call_args[1]["messages"]
    roles = {m["role"] for m in passed_messages}
    assert {"system", "user"}.issubset(roles)

def test_fact_extractor_custom_prompt_override():
    llm = StubLLMValid()
    custom_prompt = "You are a specialized fact extraction model."
    extractor = FactExtractor(llm, custom_fact_prompt=custom_prompt)
    facts = extractor.extract(make_messages(), "flattened", is_agent_memory=False)
    assert "User likes Python" in facts

# -----------------------------
# Edge case: empty messages list
# -----------------------------

def test_fact_extractor_empty_messages_list():
    extractor = FactExtractor(StubLLMValid())
    facts = extractor.extract([], "", is_agent_memory=False)
    # Prompt still built; LLM returns facts irrespective. We accept returned facts.
    assert facts == ["User likes Python", "Works at Acme Corp"]

# -----------------------------
# Re-entrancy / idempotence
# -----------------------------

def test_fact_extractor_multiple_calls_consistent():
    extractor = FactExtractor(StubLLMValid())
    first = extractor.extract(make_messages(), "parsed", is_agent_memory=False)
    second = extractor.extract(make_messages(), "parsed", is_agent_memory=False)
    assert first == second

# -----------------------------
# Large content robustness (truncated handling)
# -----------------------------

def test_fact_extractor_large_input_resilience():
    messages = [{"role": "user", "content": "A" * 10000}]
    extractor = FactExtractor(StubLLMValid())
    facts = extractor.extract(messages, "user: " + "A" * 200, is_agent_memory=False)
    # Stub returns fixed facts regardless of size
    assert len(facts) == 2

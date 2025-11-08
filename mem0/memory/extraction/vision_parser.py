"""
VisionParser: modularized extraction of image/content descriptions from mixed multimodal
message inputs, migrated from legacy helper [`parse_vision_messages`](mem0/memory/utils.py:111)
and [`get_image_description`](mem0/memory/utils.py:86).

Responsibilities:
- Iterate over a list of messages (OpenAI-style or similar structured dicts).
- For each non-system message whose content includes image objects or lists of content parts,
  obtain a textual description via LLM (or return unchanged text content).
- Provide clear extension points (strategy method) for future batching / caching.

Interface:
    parser = VisionParser(llm=optional_llm, vision_details="auto")
    normalized_messages = parser.parse(messages)

Notes:
- If llm is None, falls back to original message content for image entries (raises if content is not text).
- Maintains same output shape as legacy function so downstream parsing remains compatible.

Errors:
- Individual image download/description failures raise Exception similar to legacy path (to signal ingestion issues).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class VisionParser:
    def __init__(self, llm=None, vision_details: str = "auto"):
        self.llm = llm
        self.vision_details = vision_details

    # --- Core helpers ---

    def _describe_image(self, image_obj: Any) -> str:
        """
        Return textual description for an image input.
        Accepts either:
          - str URL
          - message content structure with 'content' list parts including image_url
        """
        if self.llm is None:
            # Without LLM vision support, return placeholder or raise
            if isinstance(image_obj, str):
                return f"[Image: {image_obj}]"
            raise Exception("LLM vision not enabled; cannot describe complex image structure.")

        if isinstance(image_obj, str):
            # Build simple multimodal prompt
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "A user is providing an image. Provide a high level description of the image "
                                "and do not include any additional commentary."
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": image_obj, "detail": self.vision_details}},
                    ],
                }
            ]
        else:
            # Assume already structured list message (legacy compatibility)
            messages = [image_obj]

        return self.llm.generate_response(messages=messages)

    def _normalize_single_message(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """
        Produce a normalized message dict with textual content.
        System messages are passed through unchanged.
        """
        if msg.get("role") == "system":
            return msg

        content = msg.get("content")

        # Case 1: list of parts (could include multiple image_url items)
        if isinstance(content, list):
            try:
                description = self._describe_image(msg)
            except Exception as e:
                raise Exception(f"Error while processing multimodal content: {e}")
            return {"role": msg.get("role"), "content": description}

        # Case 2: single dict indicating image
        if isinstance(content, dict) and content.get("type") == "image_url":
            image_url = content.get("image_url", {}).get("url")
            if not image_url:
                raise Exception("Invalid image_url message structure.")
            try:
                description = self._describe_image(image_url)
            except Exception as e:
                raise Exception(f"Error while downloading {image_url}: {e}")
            return {"role": msg.get("role"), "content": description}

        # Case 3: plain text
        return msg

    # --- Public API ---

    def parse(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert multimodal messages into pure text messages.
        """
        normalized: List[Dict[str, Any]] = []
        for m in messages:
            normalized.append(self._normalize_single_message(m))
        return normalized


__all__ = ["VisionParser"]

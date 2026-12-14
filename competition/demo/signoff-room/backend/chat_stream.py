"""One streamed chat completion folded into an assistant message, and the small formatting both agent loops share."""

import json
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

RESULT_PREVIEW_CHARS = 220

Event = dict[str, Any]
StreamChat = Callable[[dict[str, Any]], AsyncIterator[dict[str, Any]]]


async def stream_assistant_message(
    stream_chat: StreamChat, payload: dict[str, Any], message: dict[str, Any], usage: dict[str, Any] | None = None
) -> AsyncIterator[Event]:
    """Stream one assistant turn into ``message`` (content, reasoning_content, tool_calls), yielding its text as
    ``token`` events; a chunk's ``usage``, when the server sends one, is copied into ``usage``."""
    content, reasoning, calls = [], [], {}
    async for chunk in stream_chat(payload):
        if usage is not None and chunk.get("usage"):
            usage.update(chunk["usage"])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if thought:
                reasoning.append(thought)
            if delta.get("content"):
                content.append(delta["content"])
                yield {"type": "token", "text": delta["content"]}
            for part in delta.get("tool_calls") or []:
                slot = calls.setdefault(part.get("index", 0), {"id": "", "name": "", "arguments": ""})
                fn = part.get("function") or {}
                slot["id"] = part.get("id") or slot["id"]
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
    message.update(role="assistant", content="".join(content))
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = [
            {
                "id": slot["id"] or f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": slot["name"], "arguments": slot["arguments"] or "{}"},
            }
            for _, slot in sorted(calls.items())
        ]


def parse_arguments(call: dict[str, Any]) -> dict[str, Any]:
    raw = call["function"].get("arguments") or "{}"
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def preview(text: str) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= RESULT_PREVIEW_CHARS else flat[: RESULT_PREVIEW_CHARS - 1] + "…"

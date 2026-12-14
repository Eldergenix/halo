"""Build the room's agent harness from the host's environment, or return None when ``HARNESS_ENABLED`` is unset.

| Variable | Meaning |
| --- | --- |
| ``HARNESS_ENABLED`` | ``1`` turns ``/agent`` on |
| ``HARNESS_MODEL_URL``, ``HARNESS_MODEL``, ``HARNESS_MODEL_KEY`` | an OpenAI-compatible chat API for the harness; unset uses the SignOff model |
| ``HARNESS_PRICE_IN``, ``HARNESS_PRICE_OUT`` | dollars per million tokens, for the meter and the session budget |
| ``HARNESS_MCP_SERVERS`` | JSON list of MCP servers (``mcp_servers.py``); unset mounts Firecrawl's hosted server with ``FIRECRAWL_API_KEY`` |
| ``HARNESS_SANDBOX`` | ``baseten`` (default, needs ``BASETEN_API_KEY``) or ``local`` (no isolation) |
| ``HARNESS_SIGNOFF_GATE`` | ``ask`` (default) or ``decisions`` (needs ``OPENAI_API_KEY``); ``HARNESS_DECISIONS_THRESHOLD`` |
| ``HARNESS_DAILY_COST``, ``HARNESS_DAILY_SESSIONS`` | model dollars and new sessions per UTC day across everyone |
"""

import json
import os
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
from chat_stream import StreamChat
from harness import Harness, HarnessLimits
from mcp_servers import McpHub, McpServerSpec, parse_server_specs
from sandboxes import BasetenSandbox, LocalSandbox, Sandbox
from signoff_gate import AskGate, DecisionsGate, SignoffGate

FIRECRAWL_HOSTED_MCP = "https://mcp.firecrawl.dev/v2/mcp"


def _openai_compatible_chat(base_url: str, api_key: str) -> StreamChat:
    client = httpx.AsyncClient(
        base_url=base_url.rstrip("/"), headers={"authorization": f"Bearer {api_key}"}, timeout=httpx.Timeout(300)
    )

    async def stream_chat(payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        async with client.stream("POST", "/chat/completions", json=payload) as res:
            if res.status_code != 200:
                body = (await res.aread()).decode(errors="replace")[:300]
                raise RuntimeError(f"harness model answered {res.status_code}: {body}")
            async for line in res.aiter_lines():
                if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                    yield json.loads(line[5:])

    return stream_chat


def _server_specs() -> list[McpServerSpec]:
    raw = os.environ.get("HARNESS_MCP_SERVERS")
    if raw is not None:
        return parse_server_specs(raw)
    if "FIRECRAWL_API_KEY" not in os.environ:
        raise KeyError("HARNESS_ENABLED needs FIRECRAWL_API_KEY, or HARNESS_MCP_SERVERS naming the servers to mount")
    headers = {"Authorization": "Bearer $FIRECRAWL_API_KEY", "X-Firecrawl-Origin": "signoff-room"}
    return [McpServerSpec(name="firecrawl", url=FIRECRAWL_HOSTED_MCP, headers=headers)]


def _sandbox_opener() -> Callable[[], Any]:
    kind = os.environ.get("HARNESS_SANDBOX", "baseten")
    if kind == "baseten":
        if "BASETEN_API_KEY" not in os.environ:
            raise KeyError("HARNESS_SANDBOX=baseten needs BASETEN_API_KEY; set it, or HARNESS_SANDBOX=local for dev")

        async def open_baseten() -> Sandbox:
            return await BasetenSandbox.create(os.environ.get("HARNESS_SANDBOX_IMAGE") or None)

        return open_baseten
    if kind == "local":

        async def open_local() -> Sandbox:
            return LocalSandbox()

        return open_local
    raise ValueError(f"HARNESS_SANDBOX must be baseten or local, not {kind!r}")


def _gate() -> SignoffGate:
    kind = os.environ.get("HARNESS_SIGNOFF_GATE", "ask")
    if kind == "ask":
        return AskGate()
    if kind == "decisions":
        if "OPENAI_API_KEY" not in os.environ:
            raise KeyError("HARNESS_SIGNOFF_GATE=decisions needs OPENAI_API_KEY")
        return DecisionsGate(os.environ["OPENAI_API_KEY"], float(os.environ.get("HARNESS_DECISIONS_THRESHOLD", "0.5")))
    raise ValueError(f"HARNESS_SIGNOFF_GATE must be ask or decisions, not {kind!r}")


def build_harness_from_env(signoff_model: str) -> Callable[[StreamChat], Harness] | None:
    """The ``build_harness`` argument of ``build_web``; configuration errors raise here, at startup."""
    if os.environ.get("HARNESS_ENABLED") != "1":
        return None
    url = os.environ.get("HARNESS_MODEL_URL")
    own_chat = _openai_compatible_chat(url, os.environ["HARNESS_MODEL_KEY"]) if url else None
    model = os.environ["HARNESS_MODEL"] if url else signoff_model
    hub = McpHub(_server_specs())
    open_sandbox = _sandbox_opener()
    gate = _gate()
    prices = (float(os.environ.get("HARNESS_PRICE_IN", "0")), float(os.environ.get("HARNESS_PRICE_OUT", "0")))
    defaults = HarnessLimits()
    limits = HarnessLimits(
        daily_cost=float(os.environ.get("HARNESS_DAILY_COST", defaults.daily_cost)),
        daily_sessions=int(os.environ.get("HARNESS_DAILY_SESSIONS", defaults.daily_sessions)),
    )

    def build(tracked_chat: StreamChat) -> Harness:
        return Harness(own_chat or tracked_chat, model, hub, gate, open_sandbox, limits, prices)

    return build

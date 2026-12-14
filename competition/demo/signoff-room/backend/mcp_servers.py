"""MCP servers the harness mounts as tools: every tool a server lists becomes one OpenAI function tool.

A server is named in ``HARNESS_MCP_SERVERS`` as JSON, either ``{"name", "command", "args", "env"}`` for a stdio
server (Firecrawl's ``firecrawl-mcp``) or ``{"name", "url", "headers"}`` for a streamable-HTTP one (Firecrawl's hosted
``https://mcp.firecrawl.dev/v2/mcp``, a Baseten sandbox's ``<url>/mcp``). ``$VAR`` in env and header values reads the
host's environment, so no key sits in the JSON.
"""

import json
import os
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

_ENV_REF = re.compile(r"\$([A-Z_][A-Z0-9_]*)")


def _expand(value: str) -> str:
    def lookup(match: re.Match) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise KeyError(f"MCP server config names ${name}, which is not set in the environment")
        return os.environ[name]

    return _ENV_REF.sub(lookup, value)


@dataclass
class McpServerSpec:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.command is None) == (self.url is None):
            raise ValueError(f"MCP server {self.name!r} needs exactly one of command (stdio) or url (HTTP)")


def parse_server_specs(raw: str) -> list[McpServerSpec]:
    """``raw`` is a JSON list of server objects; an empty string means no servers."""
    if not raw.strip():
        return []
    return [McpServerSpec(**item) for item in json.loads(raw)]


class McpHub:
    """Open sessions to every configured server and route tool calls to the server that lists the tool."""

    def __init__(self, specs: list[McpServerSpec]) -> None:
        self._specs = specs
        self._stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}
        self._owner: dict[str, str] = {}
        self._read_only: set[str] = set()
        self.tools: list[dict[str, Any]] = []

    async def open(self) -> None:
        """Connect every server; on a failure the servers already started are stopped before the error propagates."""
        try:
            await self._open_all()
        except BaseException:
            await self._stack.aclose()
            raise

    async def _open_all(self) -> None:
        for spec in self._specs:
            if spec.command is not None:
                params = StdioServerParameters(
                    command=spec.command,
                    args=spec.args,
                    env={**os.environ, **{k: _expand(v) for k, v in spec.env.items()}},
                )
                read, write = await self._stack.enter_async_context(stdio_client(params))
            else:
                headers = {k: _expand(v) for k, v in spec.headers.items()}
                http_client = await self._stack.enter_async_context(create_mcp_http_client(headers=headers))
                read, write = await self._stack.enter_async_context(
                    streamable_http_client(spec.url, http_client=http_client)
                )
            session = await self._stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._sessions[spec.name] = session
            for tool in (await session.list_tools()).tools:
                if tool.name in self._owner:
                    raise ValueError(
                        f"MCP tool {tool.name!r} is listed by both {self._owner[tool.name]!r} and {spec.name!r}"
                    )
                self._owner[tool.name] = spec.name
                if tool.annotations is not None and tool.annotations.read_only_hint:
                    self._read_only.add(tool.name)
                self.tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": tool.input_schema or {"type": "object", "properties": {}},
                        },
                    }
                )

    def server_of(self, tool_name: str) -> str | None:
        return self._owner.get(tool_name)

    def is_read_only(self, tool_name: str) -> bool:
        """Whether the tool's server marks it ``readOnlyHint`` in the tool's MCP annotations."""
        return tool_name in self._read_only

    async def call(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """The tool's text content; an MCP error comes back as text the model reads, prefixed ``Error:``."""
        session = self._sessions[self._owner[tool_name]]
        result = await session.call_tool(tool_name, arguments)
        text = "\n".join(part.text for part in result.content if getattr(part, "type", "") == "text")
        return f"Error: {text}" if result.is_error else text

    async def close(self) -> None:
        await self._stack.aclose()

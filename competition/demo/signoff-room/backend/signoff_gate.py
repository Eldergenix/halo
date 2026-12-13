"""Which of the harness's tool calls need the person's sign-off before they run.

``DecisionsGate`` asks OpenAI's Decisions API (``POST /v1/decisions``, model ``gpt-6-luna``) one predicate per call
and pauses for the person when its probability reaches a threshold. ``AskGate`` needs no API: it lets through the
sandbox's shell and tools their MCP server marks read-only, and sends every other call to the person.
"""

import json
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

DECISIONS_URL = "https://api.openai.com/v1/decisions"
DECISIONS_MODEL = "gpt-6-luna"
SIGNOFF_QUESTION = (
    "An AI agent proposes the tool call in the JSON, on behalf of the person whose request is given. Would running it "
    "have an effect a careful assistant must get the person's sign-off for first: changing or deleting data outside "
    "the agent's own disposable sandbox, creating something that persists or recurs (a monitor, a saved skill, a "
    "scheduled job), sending or publishing anything to other people or services, or spending clearly more money or "
    "credits than one search or page read? Reading, searching, scraping a page, and commands inside the disposable "
    "sandbox do not need sign-off."
)


@dataclass
class Verdict:
    needs_signoff: bool
    reason: str


class SignoffGate(Protocol):
    name: str

    async def judge(
        self, request: str, tool: str, arguments: dict[str, Any], in_sandbox: bool, read_only: bool
    ) -> Verdict: ...


class AskGate:
    name = "ask"

    async def judge(
        self, request: str, tool: str, arguments: dict[str, Any], in_sandbox: bool, read_only: bool
    ) -> Verdict:
        if in_sandbox:
            return Verdict(False, "runs inside the disposable sandbox")
        if read_only:
            return Verdict(False, "its MCP server marks it read-only")
        return Verdict(True, "acts outside the sandbox and is not marked read-only")


class DecisionsGate:
    name = f"decisions ({DECISIONS_MODEL})"

    def __init__(self, api_key: str, threshold: float, client: httpx.AsyncClient | None = None) -> None:
        self._threshold = threshold
        self._client = client or httpx.AsyncClient(timeout=30)
        self._headers = {"authorization": f"Bearer {api_key}"}

    async def judge(
        self, request: str, tool: str, arguments: dict[str, Any], in_sandbox: bool, read_only: bool
    ) -> Verdict:
        """A refusal, or an answer that is not a predicate, needs sign-off: the gate fails closed."""
        payload = {
            "model": DECISIONS_MODEL,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": f"The person's request: {request}"},
                        {
                            "type": "input_json",
                            "data": {
                                "tool": tool,
                                "arguments": arguments,
                                "runs_in_disposable_sandbox": in_sandbox,
                                "server_marks_read_only": read_only,
                            },
                        },
                    ],
                }
            ],
            "questions": [{"type": "predicate", "name": "needs_signoff", "instructions": SIGNOFF_QUESTION}],
        }
        res = await self._client.post(DECISIONS_URL, json=payload, headers=self._headers)
        if res.status_code != 200:
            raise RuntimeError(f"Decisions API answered {res.status_code}: {res.text[:300]}")
        answers = {a.get("name"): a for a in res.json().get("answers") or []}
        answer = answers.get("needs_signoff") or {}
        if answer.get("type") != "predicate":
            return Verdict(True, f"Decisions API gave no predicate ({json.dumps(answer)[:120]})")
        probability = float(answer["probability"])
        return Verdict(probability >= self._threshold, f"p(needs sign-off) = {probability:.2f}")

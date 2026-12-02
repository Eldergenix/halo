"""Probe a running vLLM server that serves Muse-Glimmer-30B with its `muse_glimmer` tool and reasoning parsers and
Halo's Glimmer chat template. Standard library only, so it runs beside the server in the vLLM image.

    python server_probe.py --base_url http://localhost:8000 --model meta-models/Muse-Glimmer-30B \\
        --requests requests.json --output probes.json

``requests.json`` comes from ``scripts/environments/signoff/glimmer_checks.py requests``: SignOff episode openings
(system and user turns) with the environment's tool schemas. For each request and reasoning level the probe samples
the first reply and audits it: calls to the offered tools with their required arguments, or a STATUS line, and no
chat-protocol markup left in the content. The level reaches the template as ``reasoning_effort``, as Halo's rollouts send it.
"""

import argparse
import json
import sys
import urllib.request

LEVELS = ("high", "low")
MAX_TOKENS = 4096
PROTOCOL_MARKUP = ("<atem:", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "to=self", "<tool_output")


def post(base_url: str, path: str, body: dict, timeout: float = 600.0) -> dict:
    request = urllib.request.Request(
        base_url.rstrip("/") + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict}


def _is_valid_value(value, schema: dict) -> bool:
    """The value fits its property schema's enum and basic JSON type (a bool is not a number)."""
    if "enum" in schema and value not in schema["enum"]:
        return False
    expected = _TYPES.get(schema.get("type"))
    if expected is None:
        return True
    if isinstance(value, bool) and schema.get("type") in ("number", "integer"):
        return False
    return isinstance(value, expected)


def _is_valid_call(call: dict, schemas: dict[str, dict]) -> bool:
    """A call to one of the offered tools whose arguments are a JSON object holding that tool's required fields, each
    argument fitting its declared enum and type."""
    try:
        name, arguments = call["function"]["name"], json.loads(call["function"]["arguments"] or "{}")
    except (json.JSONDecodeError, KeyError, TypeError):
        return False
    if name not in schemas or not isinstance(arguments, dict):
        return False
    properties = schemas[name].get("properties", {})
    return set(schemas[name].get("required", [])) <= set(arguments) and all(
        _is_valid_value(v, properties[k]) for k, v in arguments.items() if k in properties
    )


def audit_reply(message: dict, tools: list[dict]) -> dict:
    """Whether a reply parsed cleanly: valid calls to the offered tools, or a STATUS line, and no markup."""
    schemas = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
    content = message.get("content") or ""
    calls = message.get("tool_calls") or []
    arguments_ok = all(_is_valid_call(call, schemas) for call in calls)
    leaked = sorted(mark for mark in PROTOCOL_MARKUP if mark in content)
    answered = bool(calls) or content.lstrip().upper().startswith("STATUS:")
    return {
        "tool_calls": len(calls),
        "arguments_ok": arguments_ok,
        "leaked_markup": leaked,
        "parsed": answered and arguments_ok and not leaked,
    }


def probe_request(base_url: str, model: str, request: dict, level: str) -> dict:
    chat = post(
        base_url,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": request["messages"],
            "tools": request["tools"],
            "temperature": 1.0,
            "max_tokens": MAX_TOKENS,
            "chat_template_kwargs": {"reasoning_effort": level},
        },
    )
    choice = chat["choices"][0]
    return {
        "id": request["id"],
        "family": request["family"],
        "level": level,
        "finish_reason": choice["finish_reason"],
        "completion_tokens": chat["usage"]["completion_tokens"],
        "has_reasoning": bool(choice["message"].get("reasoning_content")),
        **audit_reply(choice["message"], request["tools"]),
    }


def run_probes(base_url: str, model: str, requests: list[dict]) -> list[dict]:
    return [probe_request(base_url, model, request, level) for request in requests for level in LEVELS]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base_url", default="http://localhost:8000", help="Server root, without /v1.")
    p.add_argument("--model", default="meta-models/Muse-Glimmer-30B", help="Served model name.")
    p.add_argument("--requests", required=True, help="requests.json from glimmer_checks.py requests.")
    p.add_argument("--output", required=True, help="Where to write the probe records.")
    args = p.parse_args()
    with open(args.requests) as fh:
        requests = json.load(fh)
    records = run_probes(args.base_url, args.model, requests)
    with open(args.output, "w") as fh:
        json.dump(records, fh)
    parsed = sum(r["parsed"] for r in records)
    sys.stdout.write(json.dumps({"probes": len(records), "parsed": parsed, "output": args.output}) + "\n")


if __name__ == "__main__":
    main()

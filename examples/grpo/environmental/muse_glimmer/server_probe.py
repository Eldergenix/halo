"""Probe a running vLLM server that serves Muse-Glimmer-30B with the Muse tool parser plugin. Standard library only, so
it runs beside the server in the vLLM image.

    python server_probe.py --base_url http://localhost:8000 --model meta-models/Muse-Glimmer-30B \\
        --requests requests.json --output probes.json

``requests.json`` comes from ``scripts/environments/signoff/glimmer_checks.py requests``: SignOff episode openings
(system and user turns) with the environment's tool schemas. For each request and reasoning strength the probe samples
the first reply and audits it: parsed tool calls with JSON-object arguments, and no chat-protocol markup left in the
content. For the first strength it also records the prompt and completion token ids and the server's log-prob of each
completion token, which the trainer side re-scores. The server needs ``--return-tokens-as-token-ids``.
"""

import argparse
import json
import sys
import urllib.request

STRENGTHS = ("high", "low")
MAX_TOKENS = 1024
PROTOCOL_MARKUP = ("<atem:", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "to=self", "<tool_output")
_TOKEN_ID_PREFIX = "token_id:"


def post(base_url: str, path: str, body: dict, timeout: float = 600.0) -> dict:
    request = urllib.request.Request(
        base_url.rstrip("/") + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def audit_reply(message: dict) -> dict:
    """Whether a reply parsed cleanly: tool calls whose arguments are JSON objects, or a STATUS line, and no markup."""
    content = message.get("content") or ""
    calls = message.get("tool_calls") or []
    arguments_ok = True
    for call in calls:
        try:
            arguments_ok &= isinstance(json.loads(call["function"]["arguments"] or "{}"), dict)
        except (json.JSONDecodeError, KeyError, TypeError):
            arguments_ok = False
    leaked = sorted(mark for mark in PROTOCOL_MARKUP if mark in content)
    answered = bool(calls) or content.lstrip().upper().startswith("STATUS:")
    return {
        "tool_calls": len(calls),
        "arguments_ok": arguments_ok,
        "leaked_markup": leaked,
        "parsed": answered and arguments_ok and not leaked,
    }


def token_ids(logprobs_content: list[dict]) -> list[int]:
    """Sampled token ids from chat logprobs, which ``--return-tokens-as-token-ids`` spells ``token_id:<id>``."""
    return [int(entry["token"].removeprefix(_TOKEN_ID_PREFIX)) for entry in logprobs_content]


def completion_logprobs(prompt_logprobs: list, ids: list[int], start: int) -> list[float]:
    """The server's log-prob of ``ids[i]`` for every ``i >= start``, from a completions call's ``prompt_logprobs``."""
    return [prompt_logprobs[i][str(ids[i])]["logprob"] for i in range(start, len(ids))]


def probe_request(base_url: str, model: str, request: dict, strength: str, *, score: bool) -> dict:
    kwargs = {"reasoning_strength": strength}
    chat = post(
        base_url,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": request["messages"],
            "tools": request["tools"],
            "temperature": 1.0,
            "max_tokens": MAX_TOKENS,
            "logprobs": True,
            "chat_template_kwargs": kwargs,
        },
    )
    choice = chat["choices"][0]
    record = {
        "id": request["id"],
        "family": request["family"],
        "strength": strength,
        "finish_reason": choice["finish_reason"],
        "completion_tokens": chat["usage"]["completion_tokens"],
        **audit_reply(choice["message"]),
    }
    if score:
        prompt_ids = post(
            base_url,
            "/tokenize",
            {
                "model": model,
                "messages": request["messages"],
                "tools": request["tools"],
                "add_generation_prompt": True,
                "chat_template_kwargs": kwargs,
            },
        )["tokens"]
        ids = prompt_ids + token_ids(choice["logprobs"]["content"])
        scored = post(
            base_url,
            "/v1/completions",
            {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0},
        )
        record |= {
            "token_ids": ids,
            "completion_start": len(prompt_ids),
            "server_logprobs": completion_logprobs(scored["choices"][0]["prompt_logprobs"], ids, len(prompt_ids)),
        }
    return record


def run_probes(base_url: str, model: str, requests: list[dict]) -> list[dict]:
    return [
        probe_request(base_url, model, request, strength, score=strength == STRENGTHS[0])
        for request in requests
        for strength in STRENGTHS
    ]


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

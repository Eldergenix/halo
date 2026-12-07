#!/usr/bin/env python
"""Answer decision_rows.py's sampling requests from an OpenAI-compatible endpoint that serves one checkpoint.

    python scripts/environments/signoff/sample_decisions.py --model <served model> \\
        --requests <dir>/requests.jsonl --tools <dir>/tools.json --output <dir>/results.jsonl

Each decision prefix is sampled as the evaluator samples it (temperature 0.7, top-p 0.95, the SignOff tools), six
times in one call; each general prompt is answered once at temperature 0. Results append to the output, so a rerun
answers only what is missing.
"""

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

from scripts.environments.signoff.decision_rows import read_jsonl
from scripts.environments.signoff.evaluate import TEMPERATURE, TOP_P

SAMPLES_PER_DECISION = 6
_DECISION_SAMPLING = {
    "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "top_k": -1,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "max_tokens": 8192,
}
_GENERAL_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "seed": 0, "max_tokens": 4096}
_ATTEMPTS = 3


def request_samples(base_url: str, body: dict) -> list[dict]:
    """The completions of one chat request as {content, reasoning, tool_calls, finish_reason}; raises after three
    failed attempts."""
    request = urllib.request.Request(
        f"{base_url}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    for attempt in range(_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                result = json.load(response)
            break
        except OSError as error:
            if attempt == _ATTEMPTS - 1:
                raise RuntimeError(f"The endpoint failed {_ATTEMPTS} times: {error}") from error
            time.sleep(5 * (attempt + 1))
    return [
        {
            "content": choice["message"].get("content") or "",
            "reasoning": choice["message"].get("reasoning") or choice["message"].get("reasoning_content") or "",
            "tool_calls": [
                {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}
                for call in choice["message"].get("tool_calls") or []
            ],
            "finish_reason": choice["finish_reason"],
        }
        for choice in result["choices"]
    ]


def answer_request(base_url: str, model: str, item: dict, tools: list[dict]) -> dict:
    body = {"model": model, "messages": item["messages"]}
    if item["kind"] == "general":
        body |= _GENERAL_SAMPLING
    else:
        body |= {"tools": tools, "n": SAMPLES_PER_DECISION, **_DECISION_SAMPLING}
    return {"key": item["key"], "plain": request_samples(base_url, body)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Model name the endpoint serves.")
    parser.add_argument("--base_url", default="http://localhost:8000/v1", help="OpenAI-compatible base URL.")
    parser.add_argument("--requests", type=Path, required=True, help="requests.jsonl or requests-guided.jsonl.")
    parser.add_argument("--tools", type=Path, required=True, help="tools.json beside the requests.")
    parser.add_argument("--output", type=Path, required=True, help="results.jsonl to append to.")
    parser.add_argument("--max_workers", type=int, default=40, help="Concurrent requests.")
    args = parser.parse_args()
    items = read_jsonl(args.requests)
    tools = json.loads(args.tools.read_text())
    done = {row["key"] for row in read_jsonl(args.output)} if args.output.exists() else set()
    pending = [item for item in items if item["key"] not in done]
    print(f"{len(done)} answered, {len(pending)} to sample", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool, args.output.open("a") as out:
        jobs = [pool.submit(answer_request, args.base_url, args.model, item, tools) for item in pending]
        for count, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            out.write(json.dumps(job.result(), ensure_ascii=False) + "\n")
            out.flush()
            if count % 100 == 0:
                print(f"{count}/{len(pending)} sampled", flush=True)
    answered = {row["key"] for row in read_jsonl(args.output)}
    if answered != {item["key"] for item in items}:
        raise RuntimeError(f"{args.output} answers {len(answered)} of {len(items)} requests")


if __name__ == "__main__":
    main()

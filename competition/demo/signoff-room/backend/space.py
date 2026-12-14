"""The SignOff room's backend on a Hugging Face CPU Space, with the model on an Inference Endpoint.

The endpoint serves eldergenix/SignOff-Muse-Glimmer-30B on Halo's vLLM image (hf_endpoint.py creates it) and scales to
zero when idle; this app serves web.py's API and reaches the endpoint with the Space's ENDPOINT_URL and HF_TOKEN secrets.
"""

import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
from harness_setup import build_harness_from_env
from web import build_web

MODEL_ID = "eldergenix/SignOff-Muse-Glimmer-30B"
# The endpoint's scale-to-zero window; /health reports "live" only inside it.
MODEL_IDLE_S = 15 * 60
# The endpoint's proxy holds a request for at most this long while a replica starts, then answers 503.
SCALE_UP_WAIT_S = 600
MODEL_STARTUP_S = 30 * 60
# The Space's DAILY_GPU_MINUTES variable, set by hf_deploy.py, sized to the account's credit balance.
DAILY_GPU_S = float(os.environ["DAILY_GPU_MINUTES"]) * 60
# A wake from zero measured 214 s on the A100 endpoint.
WAKE_S = 240

ENDPOINT_URL = os.environ["ENDPOINT_URL"].rstrip("/")
HEADERS = {"authorization": f"Bearer {os.environ['HF_TOKEN']}", "x-scale-up-timeout": str(SCALE_UP_WAIT_S)}
client = httpx.AsyncClient(headers=HEADERS, timeout=httpx.Timeout(SCALE_UP_WAIT_S + 60, connect=30))


async def stream_chat(payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
    """Stream one chat completion, retrying while the endpoint is still starting (502/503)."""
    deadline = asyncio.get_running_loop().time() + MODEL_STARTUP_S
    while True:
        async with client.stream("POST", f"{ENDPOINT_URL}/v1/chat/completions", json=payload) as res:
            if res.status_code in (502, 503) and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(10)
                continue
            if res.status_code != 200:
                body = (await res.aread()).decode(errors="replace")[:300]
                raise RuntimeError(f"endpoint answered {res.status_code}: {body}")
            async for line in res.aiter_lines():
                if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                    yield json.loads(line[5:])
            return


async def wake_model() -> None:
    """Return once the endpoint's vLLM server answers /health; a scaled-to-zero endpoint starts on the first request."""
    deadline = asyncio.get_running_loop().time() + MODEL_STARTUP_S
    while asyncio.get_running_loop().time() < deadline:
        try:
            if (await client.get(f"{ENDPOINT_URL}/health")).status_code == 200:
                return
        except httpx.TransportError:
            pass
        await asyncio.sleep(10)
    raise TimeoutError(f"the endpoint did not answer /health within {MODEL_STARTUP_S} s")


app = build_web(
    stream_chat,
    wake_model,
    MODEL_ID,
    MODEL_IDLE_S,
    DAILY_GPU_S,
    WAKE_S,
    build_harness=build_harness_from_env(MODEL_ID),
)

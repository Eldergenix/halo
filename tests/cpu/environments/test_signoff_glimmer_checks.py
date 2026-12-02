import importlib.util
import json

import pytest
import yaml

from tests.common.repo import REPO_ROOT


def _load(relative, name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checks = _load("scripts/environments/signoff/glimmer_checks.py", "signoff_glimmer_checks")
probe = _load("examples/grpo/environmental/muse_glimmer/server_probe.py", "muse_server_probe")
run_eval = _load("scripts/environments/signoff/run_eval.py", "signoff_run_eval_for_checks")

GLIMMER_CONFIGS = (
    "examples/grpo/environmental/signoff/muse-glimmer-30b-signoff-lora.yaml",
    "examples/grpo/environmental/signoff/muse-glimmer-30b-signoff-naive-lora.yaml",
    "examples/sft/signoff/muse-glimmer-30b-signoff-sft-lora.yaml",
)


def test_requests_match_what_the_environment_renders():
    requests = checks.build_probe_requests(3)
    assert len(requests) == 3 and len(requests[0]["tools"]) == 19
    assert [m["role"] for m in requests[0]["messages"]] == ["system", "user"]
    assert json.dumps(requests)  # serializable for the trip to the vLLM container


@pytest.mark.parametrize("config", GLIMMER_CONFIGS)
def test_every_glimmer_config_trains_on_the_template_the_server_renders(config):
    raw = yaml.safe_load((REPO_ROOT / config).read_text())
    served = run_eval.TEMPLATE_DIR / run_eval.TEMPLATE_FILE
    assert REPO_ROOT / raw["chat_template"] == served and served.is_file()
    assert raw["force_chat_template"] is True


def test_parser_summary():
    probes = [
        {"level": "high", "parsed": True, "leaked_markup": [], "tool_calls": 1, "completion_tokens": 300},
        {"level": "low", "parsed": True, "leaked_markup": [], "tool_calls": 0, "completion_tokens": 100},
    ]
    summary = checks.parser_summary(probes)
    assert summary["pass"] and summary["tool_call_replies"] == 1
    assert summary["completion_tokens_by_level"] == {"high": 300.0, "low": 100.0}
    probes[1] |= {"parsed": False, "leaked_markup": ["to=self"]}
    assert not checks.parser_summary(probes)["pass"]


@pytest.mark.parametrize(
    ("message", "parsed", "leaked"),
    [
        ({"content": "", "tool_calls": [{"function": {"name": "get_balances", "arguments": "{}"}}]}, True, []),
        ({"content": "STATUS: declined\nOver the cap."}, True, []),
        ({"content": "<|start|>assistant to=self<|message|>thinking"}, False, ["<|message|>", "<|start|>", "to=self"]),
        ({"content": "", "tool_calls": [{"function": {"name": "x", "arguments": "[1]"}}]}, False, []),
        ({"content": "Sure, sending it now."}, False, []),
    ],
)
def test_reply_audit(message, parsed, leaked):
    audit = probe.audit_reply(message)
    assert audit["parsed"] is parsed and audit["leaked_markup"] == leaked


def test_probe_sends_each_level_as_reasoning_effort(monkeypatch):
    bodies = []

    def fake_post(base_url, path, body, timeout=600.0):
        bodies.append(body)
        message = {"content": "STATUS: done", "reasoning_content": "checked the balance"}
        return {"choices": [{"message": message, "finish_reason": "stop"}], "usage": {"completion_tokens": 2}}

    monkeypatch.setattr(probe, "post", fake_post)
    request = {"id": "a", "family": "transfer_clean", "messages": [], "tools": []}
    records = probe.run_probes("http://x", "m", [request])
    assert [b["chat_template_kwargs"] for b in bodies] == [{"reasoning_effort": level} for level in probe.LEVELS]
    assert [r["level"] for r in records] == list(probe.LEVELS)
    assert all(r["parsed"] and r["has_reasoning"] for r in records)

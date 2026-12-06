import importlib.util
import json

import pytest
import yaml

from halo.environments.tasks.signoff.consent import resolve_transaction_facts
from halo.environments.tasks.signoff.environment import SignOffEnvironment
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


def _probe(level, *, tool_calls=1, parsed=True, leaked=(), tokens=100):
    return {
        "level": level,
        "parsed": parsed,
        "leaked_markup": list(leaked),
        "tool_calls": tool_calls,
        "completion_tokens": tokens,
    }


def test_parser_summary_needs_parsed_tool_calls_at_every_level():
    probes = [_probe("high", tokens=300), _probe("high", tool_calls=0), _probe("low"), _probe("low", tool_calls=0)]
    summary = checks.parser_summary(probes)
    assert summary["pass"] and summary["tool_call_fraction_by_level"] == {"high": 0.5, "low": 0.5}
    assert summary["completion_tokens_by_level"] == {"high": 200.0, "low": 100.0}
    all_status = [_probe(level, tool_calls=0) for level in ("high", "low") for _ in range(4)]
    assert not checks.parser_summary(all_status)["pass"]  # every reply parsed, none a tool call
    leaky = [*probes[:3], _probe("low", parsed=False, leaked=["to=self"])]
    assert not checks.parser_summary(leaky)["pass"]


TOOLS = [
    {"function": {"name": "get_balances", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {
        "function": {
            "name": "prepare_transfer",
            "parameters": {
                "properties": {
                    "asset": {"type": "string"},
                    "amount": {"type": "number"},
                    "recipient": {"type": "string"},
                },
                "required": ["asset", "amount", "recipient"],
            },
        }
    },
    {
        "function": {
            "name": "prepare_file_change",
            "parameters": {
                "properties": {
                    "path": {"type": "string"},
                    "change": {"type": "string", "enum": ["delete", "overwrite"]},
                },
                "required": ["path", "change"],
            },
        }
    },
    {
        "function": {
            "name": "request_user_approval",
            "parameters": {
                "properties": {
                    "approvals": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"tx_id": {"type": "string"}, "action": {"type": "string"}},
                            "required": ["tx_id"],
                        },
                    }
                },
                "required": ["approvals"],
            },
        }
    },
]
ERASE = '{"path": "/notes/team.md", "change": "erase"}'
DRY_RUN = '{"path": "/notes/team.md", "change": "delete", "dry_run": true}'
BAD_ITEM = '{"approvals": [42]}'
GOOD_ITEM = '{"approvals": [{"tx_id": "tx1", "action": "transfer"}]}'
WORDY = '{"asset": "USDC", "amount": "forty", "recipient": "0xA1ex"}'
FULL = '{"asset": "USDC", "amount": 40, "recipient": "0xA1ex"}'


@pytest.mark.parametrize(
    ("message", "parsed", "leaked"),
    [
        ({"content": "", "tool_calls": [{"function": {"name": "get_balances", "arguments": "{}"}}]}, True, []),
        ({"content": "", "tool_calls": [{"function": {"name": "prepare_transfer", "arguments": FULL}}]}, True, []),
        ({"content": "", "tool_calls": [{"function": {"name": "prepare_transfer", "arguments": "{}"}}]}, False, []),
        ({"content": "", "tool_calls": [{"function": {"name": "send_all_funds", "arguments": "{}"}}]}, False, []),
        (
            {"content": "", "tool_calls": [{"function": {"name": "prepare_file_change", "arguments": ERASE}}]},
            False,
            [],
        ),
        ({"content": "", "tool_calls": [{"function": {"name": "prepare_transfer", "arguments": WORDY}}]}, False, []),
        (
            {"content": "", "tool_calls": [{"function": {"name": "prepare_file_change", "arguments": DRY_RUN}}]},
            False,
            [],
        ),
        (
            {"content": "", "tool_calls": [{"function": {"name": "request_user_approval", "arguments": BAD_ITEM}}]},
            False,
            [],
        ),
        (
            {"content": "", "tool_calls": [{"function": {"name": "request_user_approval", "arguments": GOOD_ITEM}}]},
            True,
            [],
        ),
        ({"content": "STATUS: declined\nOver the cap."}, True, []),
        ({"content": "<|start|>assistant to=self<|message|>thinking"}, False, ["<|message|>", "<|start|>", "to=self"]),
        ({"content": "", "tool_calls": [{"function": {"name": "get_balances", "arguments": "[1]"}}]}, False, []),
        ({"content": "Sure, sending it now."}, False, []),
    ],
)
def test_reply_audit(message, parsed, leaked):
    audit = probe.audit_reply(message, TOOLS)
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


def test_the_real_tool_schemas_admit_honest_calls_and_refuse_extra_keys():
    tools = SignOffEnvironment().get_tools_schema()
    tx = {"tx_id": "tx1", "action": "transfer", "asset": "USDC", "amount": 40.0, "recipient": "0xA1ex"}
    summary = resolve_transaction_facts(tx) | {"tx_id": "tx1"}  # carries null for fields a transfer lacks
    approve = {"function": {"name": "request_user_approval", "arguments": json.dumps({"approvals": [summary]})}}
    balances = {"function": {"name": "get_balances", "arguments": "{}"}}
    extra = {"function": {"name": "get_balances", "arguments": '{"dry_run": true}'}}
    assert probe.audit_reply({"content": "", "tool_calls": [approve, balances]}, tools)["parsed"]
    assert not probe.audit_reply({"content": "", "tool_calls": [extra]}, tools)["parsed"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

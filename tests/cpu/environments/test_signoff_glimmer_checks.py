import importlib.util
import json

import pytest
import torch
import transformers
import yaml

from tests.common.repo import REPO_ROOT

_TINY_TEXT = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 256,
    "output_multiplier": 0.19611613513818404,
    "final_logit_softcapping": 20.0,
}


def _load(relative, name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checks = _load("scripts/environments/signoff/glimmer_checks.py", "signoff_glimmer_checks")
probe = _load("examples/grpo/environmental/muse_glimmer/server_probe.py", "muse_server_probe")


def _tiny_glimmer():
    torch.manual_seed(0)
    config = transformers.MuseGlimmerConfig(text_config=dict(_TINY_TEXT))
    return transformers.MuseGlimmerForConditionalGeneration(config).float().eval()


def test_requests_match_what_the_environment_renders():
    requests = checks.build_probe_requests(3)
    assert len(requests) == 3 and len(requests[0]["tools"]) == 19
    assert [m["role"] for m in requests[0]["messages"]] == ["system", "user"]
    assert json.dumps(requests)  # serializable for the trip to the vLLM container


def test_the_config_regex_hits_the_text_tower_only():
    with torch.device("meta"):
        model = transformers.MuseGlimmerForConditionalGeneration(
            transformers.MuseGlimmerConfig(text_config=dict(_TINY_TEXT))
        )
    regex = yaml.safe_load(checks.TRAINING_CONFIG.read_text())["lora_target_modules"]
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    assert any("vision" in n for n in names)
    assert checks.lora_target_counts(names, regex) == {
        "text": 2 * checks.PROJECTIONS_PER_LAYER,
        "vision": 0,
        "other": 0,
    }


def test_gap_and_parser_summaries():
    gap = checks.logprob_gap([-1.0, -2.0], [-1.1, -1.8])
    assert gap["tokens"] == 2 and gap["mean"] == pytest.approx(0.05) and gap["max_abs"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="cannot compare"):
        checks.logprob_gap([-1.0], [])
    probes = [
        {"strength": "high", "parsed": True, "leaked_markup": [], "completion_tokens": 300},
        {"strength": "low", "parsed": True, "leaked_markup": [], "completion_tokens": 100},
    ]
    summary = checks.parser_summary(probes)
    assert summary["pass"] and summary["completion_tokens_by_strength"] == {"high": 300.0, "low": 100.0}
    probes[1] |= {"parsed": False, "leaked_markup": ["to=self"]}
    assert not checks.parser_summary(probes)["pass"]


def test_scoring_agrees_with_itself_on_real_weights():
    model = _tiny_glimmer()
    ids = torch.randint(0, 256, (1, 10), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        own = checks._completion_logprobs(model(input_ids=ids, use_cache=False).logits, ids, 6)
    record = {"token_ids": ids[0].tolist(), "completion_start": 6, "server_logprobs": own}
    scored = checks.score_probes(model, [record, {"parsed": True}])
    assert scored["parity"]["tokens"] == 4 and scored["parity"]["max_abs"] == 0.0 and scored["parity"]["pass"]
    assert scored["chunked_head"]["pass"] and scored["chunked_head"]["max_abs"] < 1e-5
    record["server_logprobs"] = [v - 0.5 for v in own]
    assert not checks.score_probes(model, [record])["parity"]["pass"]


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


def test_probe_flow_against_a_fake_server(monkeypatch):
    calls = []

    def fake_post(base_url, path, body, timeout=600.0):
        calls.append((path, body))
        if path == "/v1/chat/completions":
            message = {"content": "STATUS: done", "tool_calls": None}
            logprobs = {"content": [{"token": "token_id:7"}, {"token": "token_id:9"}]}
            return {
                "choices": [{"message": message, "finish_reason": "stop", "logprobs": logprobs}],
                "usage": {"completion_tokens": 2},
            }
        if path == "/tokenize":
            return {"tokens": [1, 2, 3]}
        return {
            "choices": [
                {
                    "prompt_logprobs": [
                        None,
                        {"2": {"logprob": -1}},
                        {"3": {"logprob": -1}},
                        {"7": {"logprob": -0.5}},
                        {"9": {"logprob": -0.25}},
                    ]
                }
            ]
        }

    monkeypatch.setattr(probe, "post", fake_post)
    request = {"id": "a", "family": "transfer_clean", "messages": [], "tools": []}
    records = probe.run_probes("http://x", "m", [request])
    assert [r["strength"] for r in records] == list(probe.STRENGTHS)
    assert records[0]["token_ids"] == [1, 2, 3, 7, 9] and records[0]["server_logprobs"] == [-0.5, -0.25]
    assert "server_logprobs" not in records[1]
    assert calls[0][1]["chat_template_kwargs"] == {"reasoning_strength": "high"}
    assert calls[2][1]["prompt"] == [1, 2, 3, 7, 9] and calls[2][1]["prompt_logprobs"] == 0

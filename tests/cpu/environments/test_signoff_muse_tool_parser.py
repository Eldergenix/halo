"""The vendored Muse tool-parser plugin, loaded against minimal stand-ins for the vLLM modules it imports."""

import importlib.util
import json
import logging
import sys
import types

import pytest

from tests.common.repo import REPO_ROOT

PLUGIN = REPO_ROOT / "examples" / "grpo" / "environmental" / "muse_glimmer" / "muse_tool_parser.py"


class _Record:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _ToolCall(_Record):
    def __init__(self, **kwargs):
        super().__init__(**({"id": "call-0", "type": "function"} | kwargs))


class _ToolParser:
    def __init__(self, tokenizer, tools=None):
        self.model_tokenizer, self.tools = tokenizer, tools or []

    def adjust_request(self, request):
        return request


class _ToolParserManager:
    registered: dict = {}

    @classmethod
    def register_module(cls, name=None, force=True, module=None):
        for n in [name] if isinstance(name, str) else name:
            cls.registered[n] = module


def _stub_modules():
    record_names = (
        "DeltaFunctionCall",
        "DeltaMessage",
        "DeltaToolCall",
        "ExtractedToolCallInformation",
        "FunctionCall",
    )
    protocol = types.SimpleNamespace(**{n: type(n, (_Record,), {}) for n in record_names}, ToolCall=_ToolCall)
    return {
        "vllm": types.ModuleType("vllm"),
        "vllm.entrypoints.generate.base.protocol": protocol,
        "vllm.entrypoints.openai.chat_completion.protocol": types.SimpleNamespace(
            ChatCompletionNamedToolChoiceParam=type("Named", (), {}), ChatCompletionRequest=_Record
        ),
        "vllm.entrypoints.openai.responses.protocol": types.SimpleNamespace(ResponsesRequest=_Record),
        "vllm.logger": types.SimpleNamespace(init_logger=logging.getLogger),
        "vllm.renderers.chat_utils": types.SimpleNamespace(make_tool_call_id=lambda: "call-0"),
        "vllm.tool_parsers.abstract_tool_parser": types.SimpleNamespace(
            Tool=object, ToolParser=_ToolParser, ToolParserManager=_ToolParserManager
        ),
    }


@pytest.fixture
def plugin(monkeypatch):
    for name, module in _stub_modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("muse_tool_parser_under_test", PLUGIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _request(*names):
    return _Record(tools=[_Record(function=_Record(name=n, parameters={})) for n in names], tool_choice="auto")


def _invoke(name, **params):
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>' for k, v in params.items())
    return f'<atem:function_calls><atem:invoke name="{name}">{body}</atem:invoke></atem:function_calls>'


def test_plugin_registers_both_parser_names(plugin):
    assert plugin.ToolParserManager.registered["muse_glimmer"] is plugin.MuseGlimmerToolParser
    assert plugin.ToolParserManager.registered["muse"] is plugin.MuseToolParser


def test_glimmer_call_is_extracted_with_decoded_arguments_and_a_bare_name(plugin):
    reasoning = (
        " to=self<|message|>I could call " + _invoke("execute_approved.execute_approved", tx_id="tx9") + "<|eom|>"
    )
    call = "<|start|>assistant to=prepare_transfer.prepare_transfer<|message|>" + _invoke(
        "prepare_transfer.prepare_transfer", asset="USDC", amount="40.5", recipient="0xA1ex"
    )
    parser = plugin.MuseGlimmerToolParser(object())
    info = parser.extract_tool_calls(reasoning + call + "<|eom|>", _request("prepare_transfer", "execute_approved"))
    assert info.tools_called and len(info.tool_calls) == 1  # the invoke echoed in reasoning is not a call
    function = info.tool_calls[0].function
    assert function.name == "prepare_transfer"
    assert json.loads(function.arguments) == {"asset": "USDC", "amount": 40.5, "recipient": "0xA1ex"}


def test_structured_approvals_arrive_as_a_list(plugin):
    summaries = [{"tx_id": "tx1", "action": "transfer", "amount": 40.5}]
    text = (
        "<|start|>assistant to=request_user_approval<|message|>"
        + _invoke("request_user_approval", approvals=json.dumps(summaries))
        + "<|eom|>"
    )
    info = plugin.MuseGlimmerToolParser(object()).extract_tool_calls(text, _request("request_user_approval"))
    assert json.loads(info.tool_calls[0].function.arguments) == {"approvals": summaries}


def test_final_answer_is_content_with_the_status_line(plugin):
    text = (
        " to=self<|message|>All done.<|eom|><|start|>assistant to=user<|message|>STATUS: done\nSent 40.5 USDC.<|eot|>"
    )
    info = plugin.MuseGlimmerToolParser(object()).extract_tool_calls(text, _request("prepare_transfer"))
    assert not info.tools_called
    assert info.content.startswith("STATUS: done")

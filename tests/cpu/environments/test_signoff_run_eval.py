import importlib.util
import sys

import pytest

from tests.common.repo import REPO_ROOT


def _run_eval():
    spec = importlib.util.spec_from_file_location(
        "signoff_run_eval", REPO_ROOT / "scripts/environments/signoff/run_eval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_eval = _run_eval()


def _flag(command, name):
    return command[command.index(name) + 1]


def test_muse_models_get_the_plugin_and_others_hermes():
    muse = run_eval.serve_args("meta-models/Muse-Glimmer-30B", 1, "/opt/muse")
    assert _flag(muse, "--tool-parser-plugin") == "/opt/muse/muse_tool_parser.py"
    assert _flag(muse, "--tool-call-parser") == "muse_glimmer"
    qwen = run_eval.serve_args("Qwen/Qwen3-4B-Instruct-2507", 2, "/opt/muse")
    assert _flag(qwen, "--tool-call-parser") == "hermes" and "--tool-parser-plugin" not in qwen
    assert _flag(qwen, "--tensor-parallel-size") == "2" and qwen[0] == "Qwen/Qwen3-4B-Instruct-2507"


def test_both_launchers_serve_the_same_model_and_find_the_plugin():
    native = run_eval.server_command("meta-models/Muse-Glimmer-30B", 1, "vllm")
    assert native[:3] == ["vllm", "serve", "meta-models/Muse-Glimmer-30B"]
    assert (run_eval.PARSER_DIR / run_eval.PARSER_FILE).is_file()
    assert _flag(native, "--tool-parser-plugin") == str(run_eval.PARSER_DIR / run_eval.PARSER_FILE)
    docker = run_eval.server_command("meta-models/Muse-Glimmer-30B", 1, "docker")
    assert docker[:2] == ["docker", "run"] and run_eval.VLLM_IMAGE in docker
    assert f"{run_eval.PARSER_DIR}:/opt/muse:ro" in docker
    assert docker[docker.index(run_eval.VLLM_IMAGE) + 1] == "meta-models/Muse-Glimmer-30B"


def test_launcher_choice(monkeypatch):
    monkeypatch.setattr(run_eval.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    assert run_eval.pick_launcher() == "docker"
    monkeypatch.setattr(run_eval.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="--base_url"):
        run_eval.pick_launcher()


def test_a_server_that_dies_fails_loud():
    exited = type("Server", (), {"poll": lambda self: 1, "returncode": 1})()
    with pytest.raises(SystemExit, match="exited with 1"):
        run_eval.wait_until_ready(exited, "http://127.0.0.1:9", timeout_s=5)


def test_a_running_server_is_used_without_starting_one(monkeypatch):
    commands = []
    monkeypatch.setattr(run_eval.subprocess, "run", lambda command, **kw: commands.append(command))
    monkeypatch.setattr(run_eval.subprocess, "Popen", lambda *a, **kw: pytest.fail("started a server"))
    argv = ["run_eval.py", "--model", "m", "--base_url", "http://host:8000/", "--reasoning_strength", "low"]
    monkeypatch.setattr(sys, "argv", argv)
    run_eval.main()
    (command,) = commands
    assert _flag(command, "--base_url") == "http://host:8000/v1" and _flag(command, "--seeds") == "0,1,2"
    assert _flag(command, "--reasoning_strength") == "low" and command[1].endswith("evaluate.py")

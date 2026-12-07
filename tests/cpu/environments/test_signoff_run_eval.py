import importlib.util
import io
import json
import sys
import urllib.error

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


def _checkpoint(path, model_type):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return path


def test_the_parser_comes_from_the_config_not_the_name(tmp_path):
    merged = _checkpoint(tmp_path / "sft-signoff-merged", "muse_glimmer")  # no "muse" anywhere in the path
    assert run_eval.resolve_parser(str(merged), None) == "muse_glimmer"
    assert run_eval.resolve_parser(str(_checkpoint(tmp_path / "q", "qwen3")), None) == "hermes"
    assert run_eval.resolve_parser(str(merged), "hermes") == "hermes"
    assert run_eval.resolve_parser(str(_checkpoint(tmp_path / "m", "mistral3")), None) == "mistral"


def test_an_adapter_is_refused_with_the_merge_command(tmp_path):
    adapter = tmp_path / "signoff-adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "meta-models/Muse-Glimmer-30B"})
    )
    with pytest.raises(SystemExit, match="merge_peft_adapters.py --adapter_dir"):
        run_eval.resolve_parser(str(adapter), None)


def test_muse_serving_gets_the_engine_parsers_and_recipe_template_and_others_hermes():
    muse = run_eval.serve_args("/model", "owner/SignOff", 1, "muse_glimmer", "/opt/templates")
    assert muse[0] == "/model" and _flag(muse, "--served-model-name") == "owner/SignOff"
    assert _flag(muse, "--tool-call-parser") == "muse_glimmer" and _flag(muse, "--reasoning-parser") == "muse_glimmer"
    assert _flag(muse, "--chat-template") == "/opt/templates/muse-glimmer-reasoning-effort.jinja"
    qwen = run_eval.serve_args("Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B-Instruct-2507", 2, "hermes", "/t")
    assert _flag(qwen, "--tool-call-parser") == "hermes" and "--chat-template" not in qwen
    assert _flag(qwen, "--tensor-parallel-size") == "2"


def test_both_launchers_find_the_template_and_a_local_checkpoint(tmp_path, monkeypatch):
    template = run_eval.TEMPLATE_DIR / run_eval.TEMPLATE_FILE
    hub = run_eval.server_command("meta-models/Muse-Glimmer-30B", 1, "vllm", "muse_glimmer")
    assert hub[:3] == ["vllm", "serve", "meta-models/Muse-Glimmer-30B"] and _flag(hub, "--chat-template") == str(
        template
    )
    monkeypatch.chdir(tmp_path)
    _checkpoint(tmp_path / "merged", "muse_glimmer")
    native = run_eval.server_command("merged", 1, "vllm", "muse_glimmer")
    assert native[2] == str((tmp_path / "merged").resolve()) and _flag(native, "--served-model-name") == "merged"
    docker = run_eval.server_command("merged", 1, "docker", "muse_glimmer")
    assert (
        f"{(tmp_path / 'merged').resolve()}:/model:ro" in docker
        and f"{run_eval.TEMPLATE_DIR}:/opt/templates:ro" in docker
    )
    assert (
        docker[docker.index(run_eval.VLLM_IMAGE) + 1] == "/model" and _flag(docker, "--served-model-name") == "merged"
    )
    hub_docker = run_eval.server_command("meta-models/Muse-Glimmer-30B", 1, "docker", "muse_glimmer")
    assert not any(arg.endswith(":/model:ro") for arg in hub_docker)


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
    monkeypatch.setattr(run_eval, "is_halo_importable", lambda: True)
    monkeypatch.setattr(run_eval.subprocess, "run", lambda command, **kw: commands.append(command))
    monkeypatch.setattr(run_eval.subprocess, "Popen", lambda *a, **kw: pytest.fail("started a server"))
    argv = ["run_eval.py", "--model", "m", "--base_url", "http://host:8000/", "--reasoning_effort", "low"]
    monkeypatch.setattr(sys, "argv", argv)
    run_eval.main()
    (command,) = commands
    assert _flag(command, "--base_url") == "http://host:8000/v1" and _flag(command, "--seeds") == "0,1,2"
    assert _flag(command, "--reasoning_effort") == "low" and command[1].endswith("evaluate.py")


def test_ministral_serves_with_its_window_and_scores_without_turn_recovery(monkeypatch):
    serve = run_eval.serve_args("mistralai/Ministral-3-8B-Instruct-2512-BF16", "m", 1, "mistral", "/t")
    assert _flag(serve, "--tool-call-parser") == "mistral" and _flag(serve, "--max-model-len") == "16384"
    commands = []
    monkeypatch.setattr(run_eval, "is_halo_importable", lambda: True)
    monkeypatch.setattr(run_eval.subprocess, "run", lambda command, **kw: commands.append(command))
    argv = ["run_eval.py", "--model", "m", "--base_url", "http://host:8000", "--parser", "mistral"]
    monkeypatch.setattr(sys, "argv", argv)
    run_eval.main()
    assert "--no_turn_recovery" in commands[0]


def _docker_host(monkeypatch, local_images):
    """A host with Docker and no Halo; ``docker image inspect`` succeeds for ``local_images`` only."""
    inspected = []

    def inspect(command, **kwargs):
        inspected.append(command)
        return type("Done", (), {"returncode": 0 if command[-1] in local_images else 1})()

    monkeypatch.setattr(run_eval, "is_halo_importable", lambda: False)
    monkeypatch.setattr(run_eval.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    monkeypatch.setattr(run_eval.subprocess, "run", inspect)
    return inspected


def test_a_host_without_halo_runs_the_evaluator_in_the_halo_image(tmp_path, monkeypatch):
    _docker_host(monkeypatch, local_images=())
    args = run_eval.argparse.Namespace(model="owner/model", seeds="0,1,2", reasoning_effort=None)
    command = run_eval.evaluate_command(args, "http://localhost:8000", str(tmp_path), "muse_glimmer")
    assert command[:3] == ["docker", "run", "--rm"] and _flag(command, "--network") == "host"
    assert f"{run_eval.REPO_ROOT}:/workspace" in command and f"{tmp_path}:{tmp_path}" in command
    image = command.index(run_eval.PUBLIC_HALO_IMAGE)
    assert command[image + 1 : image + 3] == ["python", "scripts/environments/signoff/evaluate.py"]
    assert _flag(command, "--output_dir") == str(tmp_path) and _flag(command, "--base_url").endswith(":8000/v1")


def test_a_local_halo_image_is_preferred_to_a_pull(monkeypatch):
    inspected = _docker_host(monkeypatch, local_images=("halo:blackwell",))
    assert run_eval.resolve_halo_image() == "halo:blackwell"
    assert [command[-1] for command in inspected] == ["halo:hopper", "halo:blackwell"]


def test_no_halo_and_no_docker_names_both_ways_out(monkeypatch, tmp_path):
    monkeypatch.setattr(run_eval, "is_halo_importable", lambda: False)
    monkeypatch.setattr(run_eval.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="inside the Halo image, or on a host with Docker"):
        run_eval.evaluator_prefix(str(tmp_path))


def test_a_hub_adapter_is_refused_and_a_hub_config_is_read(monkeypatch):
    files = {
        "owner/adapter/resolve/main/adapter_config.json": {},
        "owner/full/resolve/main/config.json": {"model_type": "muse_glimmer"},
    }

    def urlopen(url, timeout):
        key = url.removeprefix(run_eval.HUB_URL + "/")
        if key not in files:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        return io.BytesIO(json.dumps(files[key]).encode())

    monkeypatch.setattr(run_eval.urllib.request, "urlopen", urlopen)
    assert run_eval.resolve_parser("owner/full", None) == "muse_glimmer"
    with pytest.raises(SystemExit, match="is a LoRA adapter"):
        run_eval.resolve_parser("owner/adapter", None)
    with pytest.raises(SystemExit, match="has no config.json"):
        run_eval.resolve_parser("owner/empty", None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

import pytest
from ruamel.yaml import YAML

from scripts.environments.signoff.prepare_mixed_sft import BASE_CONFIG, build_mixed_rows, write_recipe


def test_mixed_rows_preserve_teacher_tools_and_direct_answers():
    tool_row = {"id": "train-0", "tools": [{"type": "function"}], "prompt": [{"role": "assistant", "tool_calls": []}]}
    direct = {
        "id": "general-0",
        "tools": [],
        "prompt": [{"role": "user", "content": "Nine plus three?"}, {"role": "assistant", "content": "12"}],
    }
    rows = build_mixed_rows([tool_row], [direct], 42)
    assert {row["id"]: row for row in rows} == {"train-0": tool_row, "general-0": direct}
    with pytest.raises(ValueError, match="no-tool"):
        build_mixed_rows([tool_row], [dict(direct, tools=tool_row["tools"])], 42)
    with pytest.raises(ValueError, match="overlap"):
        build_mixed_rows([tool_row], [dict(direct, id=tool_row["id"])], 42)


def test_mix_caps_updates_and_preserves_the_optimizer_and_template(tmp_path):
    recipe = tmp_path / "mixed.yaml"
    write_recipe(recipe)
    yaml = YAML(typ="safe")
    before = yaml.load(BASE_CONFIG)
    after = yaml.load(recipe)
    assert after.pop("max_steps") == 56
    assert before.pop("output_dir") != after.pop("output_dir")
    assert before.pop("dataset") != after.pop("dataset")
    assert before == after


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

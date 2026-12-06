import importlib.util
import json
import sys

import pytest

from tests.common.repo import REPO_ROOT


def _build_dataset_module():
    path = REPO_ROOT / "scripts" / "environments" / "signoff" / "build_dataset.py"
    spec = importlib.util.spec_from_file_location("signoff_build_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_writes_splits_report_and_card(tmp_path, monkeypatch, capsys):
    script = _build_dataset_module()
    argv = ["build_dataset.py", "--output_dir", str(tmp_path), "--train_rows", "300", "--dev_rows", "30"]
    monkeypatch.setattr(sys, "argv", [*argv, "--eval_rows", "60"])
    script.main()
    rows = {
        split: [json.loads(line) for line in (tmp_path / f"{split}.jsonl").read_text().splitlines()]
        for split in ("train", "dev", "eval")
    }
    assert {split: len(r) for split, r in rows.items()} == {"train": 300, "dev": 30, "eval": 60}
    assert set(rows["train"][0]) == {"prompt", "scenario", "id", "family", "domain", "autonomy", "template_id"}
    assert json.loads(rows["eval"][0]["scenario"])["id"] == rows["eval"][0]["id"]
    report = json.loads((tmp_path / "contamination.json").read_text())
    assert report["eval"]["exact_repeats"] == 0 and report["eval"]["shared_entities"] == []
    assert report["eval"]["shared_documents"] == 0
    card = (tmp_path / "README.md").read_text()
    assert "White Circle Halo Competition" in card and "trained with Halo" in card and "| eval | 60 |" in card
    assert json.loads(capsys.readouterr().out.strip())["train"] == 300


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

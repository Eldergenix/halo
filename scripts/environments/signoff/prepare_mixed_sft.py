"""Mix direct-answer and SignOff conversations for a 56-update warm start.

Run from the checkout, then upload the two output files to halo-runs:/signoff-teacher-mixed/.
"""

import argparse
import json
import random
from pathlib import Path

from ruamel.yaml import YAML

BASE_CONFIG = Path(__file__).resolve().parents[3] / "examples/sft/signoff/muse-glimmer-30b-signoff-sft-lora.yaml"
VOLUME_DIR = "/mnt/halo/signoff-teacher-mixed"
OUTPUT_DIR = "/mnt/halo/checkpoints/sft-signoff-glimmer-mixed-lora"


def build_mixed_rows(teacher: list[dict], general: list[dict], seed: int) -> list[dict]:
    """Retain every source row and shuffle the two populations together."""
    if not teacher or not general:
        raise ValueError("Both training populations must have rows.")
    for row in general:
        turns = row["prompt"]
        if row.get("tools") != [] or [m["role"] for m in turns] != ["user", "assistant"]:
            raise ValueError(f"Expected a no-tool direct answer for {row['id']}.")
        if any(
            m.get("tool_calls") or not isinstance(m.get("content"), str) or not m["content"].strip() for m in turns
        ):
            raise ValueError(f"Invalid direct-answer conversation {row['id']}.")
    rows = teacher + general
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Training example IDs overlap.")
    random.Random(seed).shuffle(rows)
    return rows


def write_recipe(path: Path) -> None:
    """Keep the original optimizer and mask settings and cap the mixed run at 56 updates."""
    config = YAML(typ="safe").load(BASE_CONFIG)
    config.update(dataset=[f"{VOLUME_DIR}/sft.jsonl"], max_steps=56, output_dir=OUTPUT_DIR)
    with path.open("w") as out:
        YAML().dump(config, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--general", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    teacher, general = (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for path in (args.teacher, args.general)
    )
    rows = build_mixed_rows(teacher, general, seed=42)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sft.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    write_recipe(args.output_dir / "recipe.yaml")
    print(json.dumps({"teacher": len(teacher), "general": len(general), "total": len(rows)}))


if __name__ == "__main__":
    main()

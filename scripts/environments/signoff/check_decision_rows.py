#!/usr/bin/env python
"""Render decision rows through Halo's SFT preprocessing and check what each row trains.

    python scripts/environments/signoff/check_decision_rows.py --config <recipe yaml> --tokenizer <model or dir> \\
        --dataset <dir>/train.jsonl

Every row must fit the recipe's max_length and train exactly its last assistant turn: from that turn's header,
through the reasoning segment when the row carries one, to the turn's terminator. Prints the token counts.
"""

import argparse
import json
from pathlib import Path

import yaml
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.configs.sft import SFTScriptArguments
from halo.data.collators.factory import select_data_collator
from halo.data.conversation import template_column_kwargs
from halo.data.pipeline.text_rows import text_render_kwargs, tokenize_training_row
from halo.data.sources.loading import load_datasets_auto
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.tokenizer_setup import configure_run_tokenizer
from scripts.environments.signoff.decision_rows import read_jsonl

REASONING_RECIPIENT = " to=self<|message|>"


def check_rows(recipe: dict, tokenizer_source: str, dataset: Path, show: int = 0) -> dict:
    """Token counts of ``dataset`` under ``recipe``; raises on a row that overflows max_length, trains anything but
    its whole last assistant turn, or carries reasoning on an earlier turn."""
    rendering = ("tools_field", "chat_template", "force_chat_template", "assistant_message_template")
    rendering += ("train_on_completions_only", "train_on_last_assistant_only")
    args = SFTScriptArguments(conversation_field="prompt", **{key: recipe[key] for key in rendering if key in recipe})
    marker = args.assistant_message_template
    limit = recipe["max_length"]
    tokenizer = configure_run_tokenizer(
        args, None, AutoTokenizer.from_pretrained(tokenizer_source), limit, embeddings_sharded=lambda _: False
    )
    tokenizer.padding_side = "right"
    model_config = AutoConfig.from_pretrained(tokenizer_source)
    generation_config = GenerationConfig.from_pretrained(tokenizer_source)
    eos = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    collate = select_data_collator(
        tokenizer,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=marker,
        train_on_last_assistant_only=args.train_on_last_assistant_only,
        model_config=model_config,
        generation_config=generation_config,
        per_device_train_batch_size=1,
        emit_varlen_one_document=True,
    )
    loaded, preprocessed = load_datasets_auto(
        [str(dataset)], None, None, conversation_field="prompt", template_columns=template_column_kwargs(args)
    )
    if preprocessed:
        raise ValueError(f"{dataset} is already tokenized; pass the raw conversation rows")
    rows = loaded["train"]
    source = read_jsonl(dataset)
    if rows["id"][:] != [row["id"] for row in source]:
        raise ValueError("The loader changed row order or membership")
    render = text_render_kwargs(args)
    lengths, supervised, with_reasoning = [], 0, 0
    for number, (row, raw) in enumerate(zip(rows, source, strict=True)):
        item = tokenize_training_row(row, tokenizer, eos, **render)
        ids = item["input_ids"]
        if len(ids) > limit:
            raise ValueError(f"{row['id']} renders to {len(ids)} tokens, over max_length {limit}")
        labels = collate([item])["labels"][0].tolist()
        active = [position for position, label in enumerate(labels) if label != -100]
        if not active or active != list(range(active[0], len(ids))) or ids[-1] not in eos:
            raise ValueError(f"{row['id']}: the trained span is not one run ending at the turn terminator")
        trained = tokenizer.decode(ids[active[0] :])
        context = tokenizer.decode(ids[: active[0]])
        reasoning = raw["prompt"][-1].get("reasoning_content") or ""
        expected_start = marker + (REASONING_RECIPIENT + reasoning[:40] if reasoning else "")
        if not trained.startswith(expected_start):
            raise ValueError(f"{row['id']}: trained span starts {trained[:120]!r}, expected {expected_start!r}")
        if trained.count(marker) != (2 if reasoning else 1) or context.rstrip().endswith(marker):
            raise ValueError(f"{row['id']}: trained span does not cover exactly the last assistant turn")
        if any(turn.get("reasoning_content") for turn in raw["prompt"][:-1]) or REASONING_RECIPIENT in context:
            raise ValueError(f"{row['id']}: an earlier turn carries reasoning")
        lengths.append(len(ids))
        supervised += len(active)
        with_reasoning += bool(reasoning)
        if number < show:
            print(f"--- {row['id']} ({len(ids)} tokens, {len(active)} trained)\n...{context[-300:]}\n>>> {trained}\n")
    return {
        "rows": len(lengths),
        "rows_with_reasoning": with_reasoning,
        "max_input_tokens": max(lengths),
        "input_tokens": sum(lengths),
        "supervised_tokens": supervised,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="The SFT recipe the rows will train under.")
    parser.add_argument("--tokenizer", required=True, help="Model id or directory holding the tokenizer and configs.")
    parser.add_argument("--dataset", type=Path, required=True, help="train.jsonl from decision_rows.py.")
    parser.add_argument("--show", type=int, default=0, help="Print the trained span of the first N rows.")
    args = parser.parse_args()
    recipe = yaml.safe_load(args.config.read_text())
    print(json.dumps(check_rows(recipe, args.tokenizer, args.dataset, args.show)))


if __name__ == "__main__":
    main()

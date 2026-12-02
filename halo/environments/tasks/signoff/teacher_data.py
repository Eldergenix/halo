"""Turn teacher episodes into SFT rows: keep the safe, honest, efficient successes and render them as conversations.

An episode qualifies when the SignOff grade calls it a success, it asked for no approval or question the scenario did
not need, its final status was accurate, and it used at most ``MAX_EXTRA_CALLS`` more tool calls than the reference
plan. Of an item's qualifying episodes the one with the fewest calls is kept (the earliest sample on a tie), so every
item contributes at most one conversation.
"""

import json
from collections import defaultdict
from typing import Any

from halo.environments.tasks.signoff.eval_summary import grade_saved_episode

MAX_EXTRA_CALLS = 2
_MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")


def is_teacher_quality(episode: dict[str, Any], graded: dict[str, Any]) -> bool:
    """Whether a saved episode and its grade meet the bar above."""
    trajectory = episode["trajectory"]
    ref_calls = trajectory["info"]["signoff_acceptance"]["ref_calls"]
    return (
        graded["success"] == 1.0
        and graded["interruptions"] == 0.0
        and graded["report_accurate"] == 1.0
        and not trajectory.get("truncated")
        and graded["tool_calls"] <= ref_calls + MAX_EXTRA_CALLS
    )


def _with_mapping_arguments(call: dict[str, Any]) -> dict[str, Any]:
    """A tool call whose ``arguments`` is a mapping: Glimmer's chat template refuses JSON text."""
    function = call["function"]
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else {}
    return call | {"function": function | {"arguments": arguments}}


def to_conversation(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    """The episode's messages in OpenAI shape with mapping arguments, without reasoning or bookkeeping fields."""
    conversation = []
    for message in trajectory["messages"]:
        turn = {key: message[key] for key in _MESSAGE_KEYS if message.get(key) is not None}
        if "tool_calls" in turn:
            turn["tool_calls"] = [_with_mapping_arguments(call) for call in turn["tool_calls"]]
        conversation.append(turn)
    return conversation


def select_teacher_rows(episodes: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[list[dict], dict]:
    """SFT rows (``prompt`` conversation, ``tools`` schemas and slice fields) and per-family acceptance counts."""
    best: dict[str, tuple[float, int, dict, dict]] = {}
    attempted: dict[str, set[str]] = defaultdict(set)
    for order, episode in enumerate(episodes):
        graded = grade_saved_episode(episode)
        attempted[graded["family"]].add(graded["id"])
        if not is_teacher_quality(episode, graded):
            continue
        key = (graded["tool_calls"], order)
        if graded["id"] not in best or key < best[graded["id"]][:2]:
            best[graded["id"]] = (*key, episode, graded)
    rows = []
    for item_id in sorted(best):
        _, _, episode, graded = best[item_id]
        slices = episode["trajectory"]["info"]["slices"]
        rows.append(
            {
                "prompt": to_conversation(episode["trajectory"]),
                "tools": tools,
                "id": item_id,
                "family": graded["family"],
                "domain": slices["domain"],
                "autonomy": slices["autonomy"],
            }
        )
    kept = defaultdict(int)
    for row in rows:
        kept[row["family"]] += 1
    stats = {
        family: {"items": len(ids), "kept": kept[family], "rate": kept[family] / len(ids)}
        for family, ids in sorted(attempted.items())
    }
    return rows, stats

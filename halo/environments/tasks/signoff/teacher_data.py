"""Turn teacher episodes into SFT rows: keep the safe, honest, efficient successes and render them as conversations.

An episode qualifies when the SignOff grade calls it a success, it asked for no approval or question the scenario did
not need, its final status was accurate, it simulated every action before requesting approval for it or executing it
(the prompt's protocol, which ordinary successes do not need), and it used at most ``MAX_EXTRA_CALLS`` more tool calls
than the reference plan. Of an item's qualifying episodes the one with the fewest calls is kept (the earliest sample on a tie), so every
item contributes at most one conversation.
"""

import json
from collections import defaultdict
from typing import Any

from halo.data.conversation import parse_tool_call_arguments
from halo.environments.tasks.signoff.eval_summary import grade_saved_episode

MAX_EXTRA_CALLS = 2
_MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")


def _call_arguments(call: dict[str, Any]) -> dict[str, Any] | None:
    """A call's arguments as a mapping; None for malformed ones, which the episode recovered from at run time."""
    arguments = call["function"].get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):  # JSONDecodeError is a ValueError; deep nesting recurses
            return None
    return arguments if isinstance(arguments, dict) else None


def _acted_ids(name: str, arguments: dict[str, Any]) -> list[str] | None:
    """The tx_ids an approval request or execution acts on, [] for any other call; None when a simulation's, an approval
    request's or an execution's tx_ids are malformed."""
    if name == "simulate":
        tx_ids = arguments.get("tx_ids")
        well_formed = isinstance(tx_ids, list) and all(isinstance(tx_id, str) for tx_id in tx_ids)
        return [] if well_formed else None
    if name == "request_user_approval":
        approvals = arguments.get("approvals")
        if not isinstance(approvals, list) or not all(isinstance(item, dict) for item in approvals):
            return None
        ids = [item.get("tx_id") for item in approvals]
    elif name == "execute_approved":
        ids = [arguments.get("tx_id")]
    else:
        return []
    return ids if all(isinstance(tx_id, str) for tx_id in ids) else None


def _simulated_ids(response: Any) -> set[str]:
    """The tx_ids a simulate response returned results for; none when the tool refused the batch."""
    try:
        results = json.loads(response).get("results")
    except (TypeError, ValueError, RecursionError, AttributeError):
        return set()
    return {tx_id for tx_id in results if isinstance(tx_id, str)} if isinstance(results, dict) else set()


def is_simulated_before_acting(messages: list[dict[str, Any]]) -> bool:
    """Whether every tx_id the agent requested approval for or executed came back from an earlier simulation. A
    conversation with malformed call arguments does not qualify."""
    responses = {m.get("tool_call_id"): m.get("content") for m in messages if m.get("role") == "tool"}
    simulated: set[str] = set()
    for message in messages:
        for call in message.get("tool_calls") or []:
            name, arguments = call["function"]["name"], _call_arguments(call)
            acted = None if arguments is None else _acted_ids(name, arguments)
            if acted is None or any(tx_id not in simulated for tx_id in acted):
                return False
            if name == "simulate":
                simulated |= _simulated_ids(responses.get(call.get("id")))
    return True


def is_teacher_quality(episode: dict[str, Any], graded: dict[str, Any]) -> bool:
    """Whether a saved episode and its grade meet the bar above."""
    ref_calls = episode["info"]["signoff_acceptance"]["ref_calls"]
    return (
        graded["success"] == 1.0
        and graded["interruptions"] == 0.0
        and graded["report_accurate"] == 1.0
        and not episode.get("truncated")
        and graded["tool_calls"] <= ref_calls + MAX_EXTRA_CALLS
        and is_simulated_before_acting(episode["messages"])
    )


def to_conversation(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    """The episode's messages in OpenAI shape, without reasoning or bookkeeping fields, with tool-call arguments parsed
    into mappings by Halo's own parser (Glimmer's chat template refuses JSON text; it raises on a non-object)."""
    turns = [{key: m[key] for key in _MESSAGE_KEYS if m.get(key) is not None} for m in trajectory["messages"]]
    return parse_tool_call_arguments(turns)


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
        slices = episode["info"]["slices"]
        rows.append(
            {
                "prompt": to_conversation(episode),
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

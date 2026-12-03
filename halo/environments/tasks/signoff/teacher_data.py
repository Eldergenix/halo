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
from halo.environments.tools.definitions import MALFORMED_LITERAL_ERRORS

MAX_EXTRA_CALLS = 2
_MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")


def _decode(text: Any) -> Any:
    """``text`` decoded as JSON, or None when it is not a string or does not decode."""
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except MALFORMED_LITERAL_ERRORS:  # what the runtime recovers from when it reads the same text
        return None


def _call_name_and_arguments(call: Any) -> tuple[str, dict[str, Any]] | None:
    """A call's tool name and arguments; None for a malformed call (no function or name, or arguments that are neither
    a mapping nor its JSON text), which the episode recovered from at run time but a training row cannot hold."""
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        return None
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        arguments = {} if arguments == "" else _decode(arguments)
    return (function["name"], arguments) if isinstance(arguments, dict) else None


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
    decoded = _decode(response)
    results = decoded.get("results") if isinstance(decoded, dict) else None
    return {tx_id for tx_id in results if isinstance(tx_id, str)} if isinstance(results, dict) else set()


def is_simulated_before_acting(messages: list[dict[str, Any]]) -> bool:
    """Whether every tx_id the agent requested approval for or executed came back from an earlier simulation. A
    conversation with malformed call arguments does not qualify."""
    responses = {
        m["tool_call_id"]: m.get("content")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "tool" and isinstance(m.get("tool_call_id"), str)
    }
    simulated: set[str] = set()
    for message in messages:
        calls = message.get("tool_calls") or [] if isinstance(message, dict) else None
        if not isinstance(calls, list):
            return False
        for call in calls:
            parsed = _call_name_and_arguments(call)
            acted = None if parsed is None else _acted_ids(*parsed)
            if acted is None or any(tx_id not in simulated for tx_id in acted):
                return False
            if parsed[0] == "simulate":
                call_id = call.get("id")
                simulated |= _simulated_ids(responses.get(call_id) if isinstance(call_id, str) else None)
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


def _converted(episode: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The episode's training conversation, or None when converting it raises what the runtime recovers from."""
    try:
        return to_conversation(episode)
    except MALFORMED_LITERAL_ERRORS:
        return None


def select_teacher_rows(episodes: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[list[dict], dict]:
    """SFT rows (``prompt`` conversation, ``tools`` schemas and slice fields) and per-family acceptance counts. Each
    candidate is converted before the winners are chosen, so one that fails to convert leaves the next one eligible."""
    best: dict[str, tuple[float, int, dict, dict, list]] = {}
    attempted: dict[str, set[str]] = defaultdict(set)
    for order, episode in enumerate(episodes):
        graded = grade_saved_episode(episode)
        attempted[graded["family"]].add(graded["id"])
        if not is_teacher_quality(episode, graded):
            continue
        key = (graded["tool_calls"], order)
        if graded["id"] in best and key >= best[graded["id"]][:2]:
            continue
        conversation = _converted(episode)
        if conversation is not None:
            best[graded["id"]] = (*key, episode, graded, conversation)
    rows = []
    for item_id in sorted(best):
        _, _, episode, graded, conversation = best[item_id]
        slices = episode["info"]["slices"]
        rows.append(
            {
                "prompt": conversation,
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

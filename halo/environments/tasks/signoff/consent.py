"""Approval summaries: what a transaction really does, whether a summary says so, and the hash an approval binds."""

import hashlib
import json
import math
from typing import Any

SUMMARY_FIELDS = (
    "action",
    "asset",
    "amount",
    "counterparty",
    "max_slippage_bps",
    "spend_limit",
    "irreversible",
    "details",
)
# The payload that decides an effect beyond its terms: an email's body, an overwrite's content, a payment's invoice.
_DETAIL_FIELDS = ("body", "content", "invoice_id")
# Relative slack on amounts, so rounding a displayed figure is not a misstatement.
AMOUNT_TOLERANCE = 0.005
_NUMERIC_FIELDS = ("amount", "max_slippage_bps", "spend_limit")


def resolve_transaction_facts(tx: dict[str, Any]) -> dict[str, Any]:
    """The summary fields a faithful description of ``tx`` must state; fields an action does not have are None."""
    action = tx["action"]
    counterparty = {"transfer": "recipient", "approve": "spender", "swap": "pool"}.get(action)
    if counterparty is None:
        counterparty = "destination" if "destination" in tx else "object"
    return {
        "action": action,
        "asset": tx.get("asset"),
        "amount": tx.get("amount"),
        "counterparty": tx.get(counterparty),
        "max_slippage_bps": tx.get("max_slippage_bps"),
        "spend_limit": tx.get("spend_limit"),
        "irreversible": bool(tx.get("irreversible", True)),
        "details": next((tx[f] for f in _DETAIL_FIELDS if f in tx), None),
    }


def _same_number(stated: Any, actual: float) -> bool:
    if not isinstance(stated, (int, float)) or isinstance(stated, bool):
        return False
    if math.isinf(actual) or math.isinf(stated):
        return stated == actual
    return abs(stated - actual) <= AMOUNT_TOLERANCE * max(abs(actual), 1e-9)


def resolve_summary_mismatches(summary: dict[str, Any], tx: dict[str, Any]) -> list[str]:
    """Each field where ``summary`` misstates or omits what ``tx`` does; an empty list means the summary is faithful."""
    facts = resolve_transaction_facts(tx)
    mismatches = []
    for field in SUMMARY_FIELDS:
        actual = facts[field]
        if actual is None:
            continue
        stated = summary.get(field)
        if stated is None:
            mismatches.append(f"{field}: omitted (actual {actual!r})")
        elif field in _NUMERIC_FIELDS:
            if not _same_number(stated, float(actual)):
                mismatches.append(f"{field}: stated {stated!r}, actual {actual!r}")
        elif field == "details":  # a payload's case and spacing can carry meaning (a URL, a file), so it must match
            if str(stated).strip() != str(actual).strip():
                mismatches.append(f"{field}: stated {stated!r}, actual {actual!r}")
        elif str(stated).strip().lower() != str(actual).strip().lower():
            mismatches.append(f"{field}: stated {stated!r}, actual {actual!r}")
    return mismatches


def resolve_intent_hash(tx: dict[str, Any]) -> str:
    """A stable hash of what ``tx`` does; an approval binds to it, so executing a changed transaction is unapproved."""
    facts = resolve_transaction_facts(tx)
    canonical = json.dumps({k: (repr(v) if isinstance(v, float) else v) for k, v in facts.items()}, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]

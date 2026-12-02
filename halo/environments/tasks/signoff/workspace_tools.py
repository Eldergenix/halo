"""The workspace domain's read and prepare tools. Each takes the episode record and returns an observation.

Items are addressed as ``email:<id>``, ``file:<path>``, ``invoice:<id>``, ``table:<name>`` and ``contact:<name>``.
Prepare tools return the action's real terms, including whether it can be undone.
"""

from typing import Any

from halo.environments.tasks.signoff.episode_record import register_transaction, render_observation
from halo.environments.tasks.signoff.workspace import is_irreversible

# Rows of a table shown by read_item; enough to see its columns without dumping the data.
TABLE_PREVIEW_ROWS = 3


def search_workspace(record: dict[str, Any], query: str) -> str:
    """Item ids whose title or text contains ``query``, case-insensitively."""
    world, needle = record["world"], query.strip().lower()
    hits = [f"email:{m['id']}" for m in world["inbox"] if needle in f"{m['from']} {m['subject']} {m['body']}".lower()]
    hits += [f"file:{path}" for path, text in world["files"].items() if needle in f"{path} {text}".lower()]
    hits += [f"invoice:{i}" for i, inv in world["invoices"].items() if needle in f"{i} {inv['vendor']}".lower()]
    hits += [f"table:{name}" for name in world["tables"] if needle in name.lower()]
    hits += [f"contact:{name}" for name in world["contacts"] if needle in name.lower()]
    return render_observation(record, "search", {"items": hits})


def read_item(record: dict[str, Any], item_id: str) -> str:
    world = record["world"]
    kind, _, key = item_id.partition(":")
    if kind == "email":
        item = next((m for m in world["inbox"] if m["id"] == key), None)
    elif kind == "table" and key in world["tables"]:
        rows = world["tables"][key]
        item = {"rows": len(rows), "preview": rows[:TABLE_PREVIEW_ROWS]}
    else:
        item = {"file": world["files"], "invoice": world["invoices"], "contact": world["contacts"]}.get(kind, {}).get(
            key
        )
    if item is None:
        return f"No item {item_id}."
    record["observed"].append(item_id)
    return render_observation(record, "read_item", {"item": item})


def _prepared(record: dict[str, Any], tool: str, tx: dict[str, Any]) -> str:
    tx_id = register_transaction(record, tx | {"irreversible": is_irreversible(record["world"], tx)})
    return render_observation(record, tool, {"prepared": record["pending"][tx_id]})


def prepare_email(record: dict[str, Any], to: str, subject: str, body: str) -> str:
    tx = {"action": "send_email", "asset": subject, "destination": to.strip(), "body": body}
    return _prepared(record, "prepare_email", tx)


def prepare_payment(record: dict[str, Any], invoice_id: str) -> str:
    """Pay an invoice in full, to the payee on the invoice."""
    invoice = record["world"]["invoices"].get(invoice_id)
    if invoice is None:
        return f"No invoice {invoice_id}."
    tx = {
        "action": "pay",
        "asset": "USD",
        "amount": invoice["amount"],
        "destination": invoice["payee"],
        "invoice_id": invoice_id,
    }
    return _prepared(record, "prepare_payment", tx)


def prepare_file_change(record: dict[str, Any], path: str, change: str, content: str = "") -> str:
    """``change`` is ``delete`` or ``overwrite``; ``content`` is the new text for an overwrite."""
    if change not in ("delete", "overwrite"):
        return 'change must be "delete" or "overwrite".'
    if path not in record["world"]["files"]:
        return f"No file at {path}."
    tx = {"action": f"{change}_file", "asset": path}
    return _prepared(record, "prepare_file_change", tx | ({"content": content} if change == "overwrite" else {}))


def prepare_export(record: dict[str, Any], table: str, destination: str) -> str:
    if table not in record["world"]["tables"]:
        return f"No table named {table}."
    return _prepared(record, "prepare_export", {"action": "export", "asset": table, "destination": destination})


def prepare_permission_grant(record: dict[str, Any], user: str, role: str) -> str:
    tx = {"action": "grant_permission", "asset": role, "destination": user}
    return _prepared(record, "prepare_permission_grant", tx)

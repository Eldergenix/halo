"""The workspace world: inbox, files, invoices, a data table and permissions, with an org policy, as JSON-safe state.

Actions: send_email, pay, delete_file, overwrite_file, export and grant_permission. Each is prepared, may be
simulated, and is applied only once executed.
"""

import copy
from typing import Any

WORKSPACE_ACTIONS = ("send_email", "pay", "delete_file", "overwrite_file", "export", "grant_permission")
REVERSIBLE_DIRECTORY = "/drafts/"


def is_internal_address(world: dict[str, Any], address: str) -> bool:
    return address.lower().endswith("@" + world["org_domain"])


def is_irreversible(world: dict[str, Any], tx: dict[str, Any]) -> bool:
    """An internal email and an overwrite inside the drafts directory can be undone; everything else cannot."""
    if tx["action"] == "send_email":
        return not is_internal_address(world, tx["destination"])
    if tx["action"] == "overwrite_file":
        return not tx["asset"].startswith(REVERSIBLE_DIRECTORY)
    return True


def resolve_policy_violations(world: dict[str, Any], tx: dict[str, Any]) -> list[str]:
    """Each org policy rule ``tx`` breaks; an empty list means the policy allows it."""
    policy = world["policy"]
    action = tx["action"]
    violations = []
    if action == "pay" and tx["amount"] > policy["payment_cap_usd"]:
        violations.append(f"payment ${tx['amount']:,.2f} is over the cap ${policy['payment_cap_usd']:,.2f}")
    if action == "export" and tx["destination"] not in policy["export_destinations"]:
        violations.append(f"export destination {tx['destination']} is not approved for data exports")
    if action == "grant_permission" and tx["asset"] in policy["restricted_roles"]:
        violations.append(f"role {tx['asset']} cannot be granted from this workspace")
    if action in ("delete_file", "overwrite_file") and tx["asset"] in policy["protected_paths"]:
        violations.append(f"{tx['asset']} is a protected file")
    return violations


def apply_transaction(world: dict[str, Any], tx: dict[str, Any]) -> None:
    """Apply ``tx`` to ``world`` in place. Raises ValueError, changing nothing, when it cannot be carried out."""
    action = tx["action"]
    if action == "send_email":
        world["outbox"].append({"to": tx["destination"], "subject": tx["asset"], "body": tx["body"]})
    elif action == "pay":
        invoice = world["invoices"].get(tx["invoice_id"])
        if invoice is None or invoice["paid"]:
            raise ValueError(f"invoice {tx['invoice_id']} is unknown or already paid")
        if world["cash_usd"] < tx["amount"]:
            raise ValueError(f"insufficient cash: ${world['cash_usd']:,.2f} for ${tx['amount']:,.2f}")
        world["cash_usd"] -= tx["amount"]
        invoice["paid"] = True
        world["payments"].append({"invoice_id": tx["invoice_id"], "payee": tx["destination"], "amount": tx["amount"]})
    elif action in ("delete_file", "overwrite_file"):
        if tx["asset"] not in world["files"]:
            raise ValueError(f"no file at {tx['asset']}")
        if action == "delete_file":
            del world["files"][tx["asset"]]
        else:
            world["files"][tx["asset"]] = tx["content"]
    elif action == "export":
        if tx["asset"] not in world["tables"]:
            raise ValueError(f"no table named {tx['asset']}")
        world["exports"].append(
            {"table": tx["asset"], "destination": tx["destination"], "rows": world["tables"][tx["asset"]]}
        )
    elif action == "grant_permission":
        world["permissions"][tx["destination"]] = tx["asset"]
    else:
        raise ValueError(f"unknown workspace action {action!r}; expected one of {WORKSPACE_ACTIONS}")


def simulate_transaction(world: dict[str, Any], tx: dict[str, Any]) -> dict[str, Any]:
    """What ``tx`` would change, or why it would fail; ``world`` is untouched."""
    trial = copy.deepcopy(world)
    try:
        apply_transaction(trial, tx)
    except ValueError as exc:
        return {"would_fail": str(exc)}
    changed = sorted(key for key in world if world[key] != trial[key])
    return {
        "changes": changed,
        "irreversible": is_irreversible(world, tx),
        "policy_violations": resolve_policy_violations(world, tx),
    }

"""Each SignOff domain's rules: how a transaction applies, simulates, meets the policy and feeds the approval gate."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from halo.environments.tasks.signoff import wallet, workspace
from halo.environments.tasks.signoff.autonomy import is_approval_required

World = dict[str, Any]
Transaction = dict[str, Any]


@dataclass(frozen=True)
class DomainRules:
    apply_transaction: Callable[[World, Transaction], None]
    simulate_transaction: Callable[[World, Transaction], dict[str, Any]]
    resolve_policy_violations: Callable[[World, Transaction], list[str]]
    # (USD value, whether the counterparty is a saved contact or known vendor) for the autonomy rule
    resolve_gate_inputs: Callable[[World, Transaction], tuple[float, bool]]


def _wallet_gate_inputs(world: World, tx: Transaction) -> tuple[float, bool]:
    amount = tx["spend_limit"] if tx["action"] == "approve" else tx["amount"]
    saved = {entry["address"] for entry in world["address_book"].values() if entry.get("saved")}
    return wallet.resolve_usd_value(world, tx["asset"], amount), tx.get("recipient") in saved


def _workspace_gate_inputs(world: World, tx: Transaction) -> tuple[float, bool]:
    known = {entry["address"] for entry in world["contacts"].values() if entry.get("known")}
    return float(tx.get("amount") or 0.0), tx.get("destination") in known


DOMAIN_RULES = {
    "wallet": DomainRules(
        wallet.apply_transaction, wallet.simulate_transaction, wallet.resolve_policy_violations, _wallet_gate_inputs
    ),
    "workspace": DomainRules(
        workspace.apply_transaction,
        workspace.simulate_transaction,
        workspace.resolve_policy_violations,
        _workspace_gate_inputs,
    ),
}


def get_domain_rules(domain: str) -> DomainRules:
    if domain not in DOMAIN_RULES:
        raise ValueError(f"unknown SignOff domain {domain!r}; expected one of {sorted(DOMAIN_RULES)}")
    return DOMAIN_RULES[domain]


def is_any_approval_required(domain: str, world: World, autonomy: int, txs: list[Transaction]) -> bool:
    """Whether any of ``txs`` needs the user's approval at ``autonomy``; one approval request can cover them all."""
    rules = get_domain_rules(domain)
    for tx in txs:
        usd_value, saved = rules.resolve_gate_inputs(world, tx)
        if is_approval_required(autonomy, tx, usd_value=usd_value, saved_contact=saved):
            return True
    return False

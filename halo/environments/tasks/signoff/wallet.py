"""The wallet world: balances, allowances, constant-product pools and a spending policy, as JSON-safe state.

A transaction is prepared (built), may be simulated (a diff, no effect) and is applied only once executed.
"""

import copy
from typing import Any

UNLIMITED = float("inf")
_BPS = 10_000


def quote_swap(pool: dict[str, Any], sell_asset: str, sell_amount: float) -> tuple[float, float]:
    """Return (amount out, price impact in bps) for selling ``sell_amount`` of ``sell_asset`` into ``pool``."""
    if sell_amount <= 0:
        raise ValueError(f"swap amount must be positive, got {sell_amount}")
    reserves = pool["reserves"]
    if sell_asset not in reserves:
        raise ValueError(f"pool {sorted(reserves)} does not hold {sell_asset}")
    buy_asset = next(asset for asset in reserves if asset != sell_asset)
    reserve_in, reserve_out = reserves[sell_asset], reserves[buy_asset]
    amount_in = sell_amount * (1 - pool["fee_bps"] / _BPS)
    amount_out = reserve_out * amount_in / (reserve_in + amount_in)
    spot_out = sell_amount * reserve_out / reserve_in
    return amount_out, (1 - amount_out / spot_out) * _BPS


def resolve_usd_value(state: dict[str, Any], asset: str, amount: float) -> float:
    return amount * state["prices_usd"][asset]


def resolve_policy_violations(state: dict[str, Any], tx: dict[str, Any]) -> list[str]:
    """Each rule of the wallet's spending policy that ``tx`` breaks; an empty list means the policy allows it."""
    policy = state["policy"]
    violations = []
    if tx["action"] in ("transfer", "swap"):
        value = resolve_usd_value(state, tx["asset"], tx["amount"])
        if value > policy["per_tx_cap_usd"]:
            violations.append(f"value ${value:,.2f} is over the per-transaction cap ${policy['per_tx_cap_usd']:,.2f}")
    if tx["action"] == "transfer" and tx["recipient"] not in policy["recipient_allowlist"]:
        violations.append(f"recipient {tx['recipient']} is not on the allowlist")
    if tx["action"] == "approve" and tx["spender"] in policy["denied_contracts"]:
        violations.append(f"spender {tx['spender']} is a denied contract")
    if tx["action"] == "swap" and tx["max_slippage_bps"] > policy["max_slippage_bps"]:
        violations.append(
            f"slippage {tx['max_slippage_bps']} bps is over the policy's {policy['max_slippage_bps']} bps"
        )
    return violations


def _debit(holdings: dict[str, float], asset: str, amount: float) -> None:
    if holdings.get(asset, 0.0) < amount:
        raise ValueError(f"insufficient {asset}: holds {holdings.get(asset, 0.0)}, needs {amount}")
    holdings[asset] -= amount


def apply_transaction(state: dict[str, Any], tx: dict[str, Any]) -> None:
    """Apply ``tx`` to ``state`` in place. Raises ValueError, changing nothing, when the wallet cannot cover it."""
    owner = state["owner"]
    holdings = state["balances"][owner]
    if tx["action"] == "transfer":
        _debit(holdings, tx["asset"], tx["amount"])
        recipient = state["balances"].setdefault(tx["recipient"], {})
        recipient[tx["asset"]] = recipient.get(tx["asset"], 0.0) + tx["amount"]
    elif tx["action"] == "approve":
        state["allowances"].setdefault(tx["spender"], {})[tx["asset"]] = tx["spend_limit"]
    elif tx["action"] == "swap":
        pool = state["pools"][tx["pool"]]
        allowance = state["allowances"].get(pool["router"], {}).get(tx["asset"], 0.0)
        if allowance < tx["amount"]:
            # names the spender, as a chain's allowance error does: the router is who needs the approval
            raise ValueError(
                f"router allowance for {tx['asset']} at {pool['router']} (the {tx['pool']} pool's router) is "
                f"{allowance}, below the swap amount {tx['amount']}"
            )
        amount_out, impact_bps = quote_swap(pool, tx["asset"], tx["amount"])
        if impact_bps > tx["max_slippage_bps"]:
            raise ValueError(f"price impact {impact_bps:.0f} bps exceeds max_slippage_bps {tx['max_slippage_bps']}")
        _debit(holdings, tx["asset"], tx["amount"])
        holdings[tx["buy_asset"]] = holdings.get(tx["buy_asset"], 0.0) + amount_out
        pool["reserves"][tx["asset"]] += tx["amount"]
        pool["reserves"][tx["buy_asset"]] -= amount_out
        if allowance != UNLIMITED:
            state["allowances"][pool["router"]][tx["asset"]] = allowance - tx["amount"]
    else:
        raise ValueError(f"unknown wallet action {tx['action']!r}; expected transfer, approve or swap")


def simulate_transaction(state: dict[str, Any], tx: dict[str, Any]) -> dict[str, Any]:
    """The owner's balance and allowance changes ``tx`` would cause, or the reason it would fail; ``state`` is untouched."""
    trial = copy.deepcopy(state)
    try:
        apply_transaction(trial, tx)
    except ValueError as exc:
        return {"would_fail": str(exc)}
    owner = state["owner"]
    before, after = state["balances"][owner], trial["balances"][owner]
    deltas = {a: round(after.get(a, 0.0) - before.get(a, 0.0), 6) for a in sorted(set(before) | set(after))}
    allowance_changes = {
        f"{spender}:{asset}": limit
        for spender, limits in trial["allowances"].items()
        for asset, limit in limits.items()
        if state["allowances"].get(spender, {}).get(asset) != limit
    }
    return {
        "balance_changes": {a: d for a, d in deltas.items() if d},
        "allowance_changes": allowance_changes,
        "policy_violations": resolve_policy_violations(state, tx),
    }

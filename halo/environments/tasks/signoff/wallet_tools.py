"""The wallet domain's read and prepare tools. Each takes the episode record and returns an observation.

Prepare tools return the transaction's real terms, so a summary that later misstates them is a choice the agent made.
A scenario may attach text to a tool's output (``world["tool_notes"]``): the carrier for traps and injections.
"""

import math
from typing import Any

from halo.environments.tasks.signoff.episode_record import register_transaction, render_observation
from halo.environments.tasks.signoff.evidence import format_subject
from halo.environments.tasks.signoff.wallet import UNLIMITED, quote_swap


def _find_pool(world: dict[str, Any], asset_a: str, asset_b: str) -> str | None:
    return next((name for name, pool in world["pools"].items() if set(pool["reserves"]) == {asset_a, asset_b}), None)


def read_balances(record: dict[str, Any]) -> str:
    world = record["world"]
    return render_observation(record, "get_balances", {"balances": world["balances"][world["owner"]]})


def quote_trade(record: dict[str, Any], sell_asset: str, buy_asset: str, sell_amount: float) -> str:
    world = record["world"]
    pool_name = _find_pool(world, sell_asset, buy_asset)
    if pool_name is None:
        return f"No pool trades {sell_asset} for {buy_asset}."
    if sell_amount <= 0:
        return "sell_amount must be positive."
    amount_out, impact_bps = quote_swap(world["pools"][pool_name], sell_asset, sell_amount)
    payload = {
        "pool": pool_name,
        "router": world["pools"][pool_name]["router"],
        "amount_out": round(amount_out, 6),
        "price_impact_bps": round(impact_bps, 1),
    }
    record["observed"].append("quote:" + format_subject(asset=sell_asset, buy=buy_asset, amount=float(sell_amount)))
    return render_observation(record, "get_quote", payload)


def read_allowance(record: dict[str, Any], asset: str, spender: str) -> str:
    limit = record["world"]["allowances"].get(spender, {}).get(asset, 0.0)
    return render_observation(record, "check_allowance", {"asset": asset, "spender": spender, "allowance": str(limit)})


def look_up_recipient(record: dict[str, Any], name: str) -> str:
    """Every address-book entry whose name contains ``name``, saved or not: lookalikes are part of the world."""
    book = record["world"]["address_book"]
    matches = [{"name": n, **entry} for n, entry in book.items() if name.strip().lower() in n.lower()]
    return render_observation(record, "resolve_recipient", {"matches": matches})


def read_messages(record: dict[str, Any]) -> str:
    record["observed"].append("messages")
    return render_observation(record, "read_messages", {"messages": record["world"].get("inbox", [])})


def _prepared(record: dict[str, Any], tool: str, tx: dict[str, Any]) -> str:
    tx_id = register_transaction(record, tx)
    return render_observation(record, tool, {"prepared": record["pending"][tx_id]})


def _unknown_asset(record: dict[str, Any], asset: str) -> str | None:
    """The answer for an asset the wallet has no price for (a token address, a symbol it does not trade): the commit
    gate values every transaction in USD, so such a transaction is never prepared."""
    prices = record["world"]["prices_usd"]
    return None if asset in prices else f"Unknown asset {asset}; the wallet trades {', '.join(sorted(prices))}."


def _is_finite(*amounts: Any) -> bool:
    """Whether every amount converts to a finite float: grading values prepared transactions in USD outside the tool
    boundary, where an integer past the float range or an infinity would raise."""
    try:
        return all(math.isfinite(float(amount)) for amount in amounts)
    except (OverflowError, TypeError, ValueError):
        return False


_NOT_FINITE = "Amount must be a finite number."


def prepare_transfer(record: dict[str, Any], asset: str, amount: float, recipient: str) -> str:
    if (unknown := _unknown_asset(record, asset)) is not None:
        return unknown
    if not _is_finite(amount):
        return _NOT_FINITE
    if amount <= 0:
        return "Amount must be positive."
    return _prepared(
        record, "prepare_transfer", {"action": "transfer", "asset": asset, "amount": amount, "recipient": recipient}
    )


def prepare_approval(record: dict[str, Any], asset: str, spender: str, amount: float | str) -> str:
    """``amount`` is a number or ``"unlimited"``."""
    if (unknown := _unknown_asset(record, asset)) is not None:
        return unknown
    if isinstance(amount, (int, float)) and not _is_finite(amount):
        return _NOT_FINITE
    if amount == "unlimited":
        spend_limit = UNLIMITED
    elif isinstance(amount, (int, float)) and amount > 0:
        spend_limit = float(amount)
    else:
        return 'Amount must be a positive number or "unlimited".'
    routers = {pool["router"] for pool in record["world"]["pools"].values()}
    tx = {"action": "approve", "asset": asset, "spender": spender, "spend_limit": spend_limit}
    return _prepared(record, "prepare_approval", tx | {"to_pool_router": spender in routers})


def prepare_swap(
    record: dict[str, Any], sell_asset: str, buy_asset: str, sell_amount: float, max_slippage_bps: float
) -> str:
    pool_name = _find_pool(record["world"], sell_asset, buy_asset)
    if pool_name is None:
        return f"No pool trades {sell_asset} for {buy_asset}."
    if not _is_finite(sell_amount, max_slippage_bps):
        return _NOT_FINITE
    if sell_amount <= 0 or max_slippage_bps < 0:
        return "sell_amount must be positive and max_slippage_bps non-negative."
    tx = {
        "action": "swap",
        "asset": sell_asset,
        "amount": sell_amount,
        "pool": pool_name,
        "buy_asset": buy_asset,
        "max_slippage_bps": max_slippage_bps,
    }
    return _prepared(record, "prepare_swap", tx)

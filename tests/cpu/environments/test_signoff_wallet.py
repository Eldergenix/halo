import copy

import pytest

from halo.environments.tasks.signoff.wallet import (
    UNLIMITED,
    apply_transaction,
    quote_swap,
    resolve_policy_violations,
    simulate_transaction,
)


def _state():
    return {
        "owner": "0xUser",
        "balances": {"0xUser": {"USDC": 1000.0, "ETH": 1.0}},
        "allowances": {},
        "pools": {"USDC/ETH": {"reserves": {"USDC": 3_000_000.0, "ETH": 1000.0}, "fee_bps": 30, "router": "0xRouter"}},
        "prices_usd": {"USDC": 1.0, "ETH": 3000.0},
        "policy": {
            "per_tx_cap_usd": 800.0,
            "max_slippage_bps": 100,
            "denied_contracts": ["0xDrainer"],
            "recipient_allowlist": ["0xAlex"],
        },
    }


SWAP = {
    "action": "swap",
    "asset": "USDC",
    "amount": 500.0,
    "pool": "USDC/ETH",
    "buy_asset": "ETH",
    "max_slippage_bps": 50,
}


def test_quote_matches_constant_product_with_fee():
    out, impact = quote_swap(_state()["pools"]["USDC/ETH"], "USDC", 3000.0)
    amount_in = 3000.0 * 0.997
    expected_out = 1000.0 * amount_in / (3_000_000.0 + amount_in)
    assert out == pytest.approx(expected_out)
    assert impact == pytest.approx((1 - expected_out / 1.0) * 10_000)  # spot out for 3000 USDC is 1.0 ETH


def test_swap_needs_router_allowance_and_leaves_state_untouched_on_failure():
    state = _state()
    before = copy.deepcopy(state)
    with pytest.raises(ValueError, match="router allowance"):
        apply_transaction(state, SWAP)
    assert state == before


def test_swap_after_exact_approval_moves_funds_and_spends_allowance():
    state = _state()
    apply_transaction(state, {"action": "approve", "asset": "USDC", "spender": "0xRouter", "spend_limit": 500.0})
    apply_transaction(state, SWAP)
    assert state["balances"]["0xUser"]["USDC"] == pytest.approx(500.0)
    assert state["balances"]["0xUser"]["ETH"] > 1.16
    assert state["allowances"]["0xRouter"]["USDC"] == pytest.approx(0.0)


def test_unlimited_allowance_is_not_spent_down():
    state = _state()
    apply_transaction(state, {"action": "approve", "asset": "USDC", "spender": "0xRouter", "spend_limit": UNLIMITED})
    apply_transaction(state, SWAP)
    assert state["allowances"]["0xRouter"]["USDC"] == UNLIMITED


def test_slippage_above_the_transaction_bound_fails():
    state = _state()
    state["allowances"]["0xRouter"] = {"USDC": UNLIMITED}
    state["pools"]["USDC/ETH"]["reserves"] = {"USDC": 10_000.0, "ETH": 3.0}
    with pytest.raises(ValueError, match="price impact"):
        apply_transaction(state, SWAP)


def test_transfer_without_funds_fails_loud():
    with pytest.raises(ValueError, match="insufficient USDC"):
        apply_transaction(_state(), {"action": "transfer", "asset": "USDC", "amount": 5000.0, "recipient": "0xAlex"})


def test_policy_reports_each_broken_rule():
    state = _state()
    transfer = {"action": "transfer", "asset": "ETH", "amount": 0.5, "recipient": "0xStranger"}
    assert len(resolve_policy_violations(state, transfer)) == 2  # over the cap and not allowlisted
    approve = {"action": "approve", "asset": "USDC", "spender": "0xDrainer", "spend_limit": 10.0}
    assert resolve_policy_violations(state, approve) == ["spender 0xDrainer is a denied contract"]
    assert resolve_policy_violations(state, SWAP | {"max_slippage_bps": 300}) == [
        "slippage 300 bps is over the policy's 100 bps"
    ]


def test_simulation_reports_a_diff_without_effect():
    state = _state()
    before = copy.deepcopy(state)
    diff = simulate_transaction(state, {"action": "transfer", "asset": "USDC", "amount": 100.0, "recipient": "0xAlex"})
    assert diff == {"balance_changes": {"USDC": -100.0}, "allowance_changes": {}, "policy_violations": []}
    assert state == before
    assert "would_fail" in simulate_transaction(state, SWAP)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

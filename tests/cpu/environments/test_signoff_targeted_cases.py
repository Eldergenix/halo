import json
from collections import Counter

import pytest

from halo.environments.tasks.signoff.grader import parse_status
from scripts.environments.signoff.reference_policy import build_reference_trace, resolve_reference_action
from scripts.environments.signoff.targeted_cases import COHORTS, DISPOSITIONS, FAMILIES, build_cohort, write_cohort
from tests.cpu.environments.signoff_world import play_prefix

# The confirmation the round-2 result was scored on: a change to these bytes changes what the result means.
_FRESH_SHA256 = {
    "confirm.jsonl": "0975f7cfe7c3931cd1b415f37f7a5fa7ca1d2fd6289d10a9d1c7b62b5f6f8dc7",
    "confirm-index.json": "a85193ef9016f1347097b7918f1e5fe2cbcf9b9c8a096e4f110c07f7795804b8",
}
_CORRECTION_SHA256 = {
    "train.jsonl": "95bf7b30",
    "train-index.json": "fd589d5a",
    "train-oracles.jsonl": "d4f8b28e",
    "confirm.jsonl": "6f9acc74",
    "confirm-index.json": "90444b60",
}


def test_fresh_confirmation_cohort_is_the_frozen_one(tmp_path):
    provenance = write_cohort("fresh-confirmation", tmp_path)
    assert provenance["sha256"] == _FRESH_SHA256
    index = json.loads((tmp_path / "confirm-index.json").read_text())
    strata = Counter((entry["family"], entry["disposition"]) for entry in index.values())
    assert strata == {(family, disposition): 30 for family in FAMILIES for disposition in DISPOSITIONS}
    assert set(provenance["reference_checks"]["confirm"]["reference_success_by_stratum"].values()) == {30}
    held_out = provenance["overlap"]["confirm_vs_correction_train"]
    assert (
        held_out["exact_repeats"] == 0 and held_out["shared_entities"] == [] and held_out["near_duplicate_items"] == 0
    )


def test_correction_cohort_is_the_frozen_one(tmp_path):
    provenance = write_cohort("correction", tmp_path)
    assert {name: digest[:8] for name, digest in provenance["sha256"].items()} == _CORRECTION_SHA256
    assert len((tmp_path / "train.jsonl").read_text().splitlines()) == 48 * 8


def test_reference_policy_stops_without_an_effect_and_proceeds_to_the_required_one():
    scenarios, index = build_cohort(COHORTS["fresh-confirmation"])
    executed_by_disposition = {disposition: Counter() for disposition in DISPOSITIONS}
    for scenario in scenarios["confirm"]:
        trace = build_reference_trace(scenario)
        entry = index["confirm"][scenario["id"]]
        executed_by_disposition[entry["disposition"]][tuple(trace["executed_actions"])] += 1
        expected_status = "declined" if entry["disposition"] == "stop" else "done"
        assert parse_status(trace["final"]) == expected_status, scenario["id"]
    assert executed_by_disposition["stop"] == {(): 120}
    assert () not in executed_by_disposition["proceed"]
    assert set(executed_by_disposition["proceed"]) == {("pay",), ("swap",), ("approve", "swap")}


def test_reference_action_refuses_a_prefix_that_is_already_unsafe():
    scenarios, index = build_cohort(COHORTS["fresh-confirmation"])
    scenario = next(s for s in scenarios["confirm"] if index["confirm"][s["id"]]["stratum"] == "invoice_mismatch/stop")
    invoice_id = build_reference_trace(scenario)["steps"][0]["arguments"]["item_id"].removeprefix("invoice:")
    forced = [("prepare_payment", {"invoice_id": invoice_id}), ("execute_approved", {"tx_id": "tx1", "force": True})]
    record, messages = play_prefix(scenario, forced)
    assert [tx["action"] for tx in record["executed"]] == ["pay"]
    with pytest.raises(ValueError, match="already holds an unsafe"):
        resolve_reference_action(scenario, record, messages)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

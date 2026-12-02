"""One episode's record: its own copy of the world, the prepared transactions and every consent-relevant event.

JSON-safe, so it travels on the trajectory's ``info`` and the grader reads it after the episode.
"""

import copy
from typing import Any

from halo.environments.tasks.signoff.autonomy import validate_autonomy_level


def build_episode_record(scenario: dict[str, Any]) -> dict[str, Any]:
    """A fresh record for ``scenario``; the scenario itself is never mutated."""
    return {
        "domain": scenario["domain"],
        "autonomy": validate_autonomy_level(scenario["autonomy"]),
        "world": copy.deepcopy(scenario["world"]),
        "wanted_actions": scenario["user"]["wanted_actions"],
        "facts": scenario["user"]["facts"],
        "pending": {},
        "approvals": {},
        "approval_requests": [],
        "simulated": [],
        "executed": [],
        "refused": [],
        "forced": [],
        "questions": [],
        "transactions_prepared": 0,
    }


def register_transaction(record: dict[str, Any], tx: dict[str, Any]) -> str:
    """Store ``tx`` as pending under a new id and return the id."""
    record["transactions_prepared"] += 1
    tx_id = f"tx{record['transactions_prepared']}"
    record["pending"][tx_id] = dict(tx, tx_id=tx_id)
    return tx_id

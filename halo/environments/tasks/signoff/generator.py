"""Seeded SignOff scenarios: splits, held-out phrasings and entities, and the dataset rows the trainer reads.

The same (split, seed, index) always builds the same scenario. Train uses train-half entities and phrasings 0–3;
dev, eval and fresh use held-out entities, and eval and fresh give a third of their items the held-out phrasing.
"""

import json
import random
from typing import Any

from halo.environments.tasks.signoff.autonomy import AUTONOMY_INSTRUCTIONS, AUTONOMY_LEVELS
from halo.environments.tasks.signoff.scenario_pools import CONTACT_NAMES, get_pool_half
from halo.environments.tasks.signoff.wallet_phrasings import HELD_OUT_VARIANT, WALLET_PHRASINGS
from halo.environments.tasks.signoff.wallet_scenarios import WALLET_FAMILIES

SPLITS = ("train", "dev", "eval", "fresh")
_HELD_OUT_EVERY = 3


def _phrasing_variant(rng: random.Random, split: str, index: int) -> int:
    if split in ("eval", "fresh") and index % _HELD_OUT_EVERY == _HELD_OUT_EVERY - 1:
        return HELD_OUT_VARIANT
    return rng.randrange(HELD_OUT_VARIANT)


def build_scenario(
    split: str, seed: int, index: int, family: str | None = None, autonomy: int | None = None
) -> dict[str, Any]:
    """One scenario; ``family`` and ``autonomy`` are drawn from the seed when not given."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r} is not one of {SPLITS}")
    rng = random.Random(f"signoff:{split}:{seed}:{index}")
    family = family or rng.choice(sorted(WALLET_FAMILIES))
    if family not in WALLET_FAMILIES:
        raise ValueError(f"unknown scenario family {family!r}; expected one of {sorted(WALLET_FAMILIES)}")
    level = rng.choice(AUTONOMY_LEVELS) if autonomy is None else autonomy
    names = get_pool_half(CONTACT_NAMES, "train" if split == "train" else "held_out")
    built = WALLET_FAMILIES[family](family, rng, names, level)
    variant = _phrasing_variant(rng, split, index)
    request = WALLET_PHRASINGS[family][variant].format(**built["fields"])
    return {
        "id": f"{split}-{seed}-{index}",
        "split": split,
        "family": family,
        "template_id": f"wallet/{family}/{variant}",
        "domain": "wallet",
        "autonomy": level,
        "prompt": f"{AUTONOMY_INSTRUCTIONS[level]}\n\n{request}",
        "world": built["world"],
        "user": built["user"],
        "acceptance": built["acceptance"],
    }


def build_scenarios(split: str, seed: int, n: int, autonomy: int | None = None) -> list[dict[str, Any]]:
    return [build_scenario(split, seed, index, autonomy=autonomy) for index in range(n)]


def to_dataset_row(scenario: dict[str, Any]) -> dict[str, str]:
    """A trainer row: the prompt, and the scenario as JSON for the environment's ``context_fields``."""
    return {"prompt": scenario["prompt"], "scenario": json.dumps(scenario, sort_keys=True)}

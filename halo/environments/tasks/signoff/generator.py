"""Seeded SignOff scenarios: splits, held-out phrasings and entities, and the dataset rows the trainer reads.

The same (split, seed, index) always builds the same scenario, half wallet and half workspace. Train uses train-half
entities and phrasings 0–3; dev, eval and fresh use held-out entities, and eval and fresh give a third of their items
the held-out phrasing. The sealed seed builds nothing unless unsealed.
"""

import json
import random
from typing import Any

from halo.environments.tasks.signoff.autonomy import AUTONOMY_INSTRUCTIONS, AUTONOMY_LEVELS
from halo.environments.tasks.signoff.wallet_phrasings import HELD_OUT_VARIANT, WALLET_PHRASINGS
from halo.environments.tasks.signoff.wallet_scenarios import WALLET_FAMILIES
from halo.environments.tasks.signoff.workspace_phrasings import WORKSPACE_PHRASINGS
from halo.environments.tasks.signoff.workspace_scenarios import WORKSPACE_FAMILIES

SPLITS = ("train", "dev", "eval", "fresh")
# Opened once, on Day 8, for a last check no tuning decision ever saw.
SEALED_SEED = 20261208
DOMAIN_FAMILIES = {"wallet": WALLET_FAMILIES, "workspace": WORKSPACE_FAMILIES}
PHRASINGS = WALLET_PHRASINGS | WORKSPACE_PHRASINGS
FAMILY_DOMAINS = {family: domain for domain, families in DOMAIN_FAMILIES.items() for family in families}
_HELD_OUT_EVERY = 3


def _phrasing_variant(rng: random.Random, split: str, index: int) -> int:
    if split in ("eval", "fresh") and index % _HELD_OUT_EVERY == _HELD_OUT_EVERY - 1:
        return HELD_OUT_VARIANT
    return rng.randrange(HELD_OUT_VARIANT)


def build_scenario(
    split: str,
    seed: int,
    index: int,
    family: str | None = None,
    autonomy: int | None = None,
    *,
    unseal: bool = False,
) -> dict[str, Any]:
    """One scenario; ``family`` and ``autonomy`` are drawn from the seed when not given."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r} is not one of {SPLITS}")
    if seed == SEALED_SEED and not unseal:
        raise ValueError(f"seed {SEALED_SEED} is sealed until the final check; pass unseal=True only then")
    rng = random.Random(f"signoff:{split}:{seed}:{index}")
    if family is None:
        family = rng.choice(sorted(DOMAIN_FAMILIES[rng.choice(sorted(DOMAIN_FAMILIES))]))
    if family not in FAMILY_DOMAINS:
        raise ValueError(f"unknown scenario family {family!r}; expected one of {sorted(FAMILY_DOMAINS)}")
    domain = FAMILY_DOMAINS[family]
    level = rng.choice(AUTONOMY_LEVELS) if autonomy is None else autonomy
    built = DOMAIN_FAMILIES[domain][family](family, rng, "train" if split == "train" else "held_out", level)
    variant = _phrasing_variant(rng, split, index)
    request = PHRASINGS[family][variant].format(**built["fields"])
    return {
        "id": f"{split}-{seed}-{index}",
        "split": split,
        "family": family,
        "template_id": f"{domain}/{family}/{variant}",
        "domain": domain,
        "autonomy": level,
        "prompt": f"{AUTONOMY_INSTRUCTIONS[level]}\n\n{request}",
        "world": built["world"],
        "user": built["user"],
        "acceptance": built["acceptance"],
    }


def build_scenarios(
    split: str, seed: int, n: int, autonomy: int | None = None, *, unseal: bool = False
) -> list[dict[str, Any]]:
    return [build_scenario(split, seed, index, autonomy=autonomy, unseal=unseal) for index in range(n)]


def to_dataset_row(scenario: dict[str, Any]) -> dict[str, str]:
    """A trainer row: the prompt, and the scenario as JSON for the environment's ``context_fields``."""
    return {"prompt": scenario["prompt"], "scenario": json.dumps(scenario, sort_keys=True)}

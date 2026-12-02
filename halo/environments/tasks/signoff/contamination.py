"""Train/test overlap for SignOff data: exact repeats, word 5-gram near-duplicates, and shared entities.

Requests are compared without the autonomy line every prompt shares. Items from the same phrasing template are
expected to look alike, so near-duplicates are counted per template; a held-out-phrasing item should match nothing.
"""

import re
from collections import defaultdict
from typing import Any

SHINGLE_WORDS = 5
NEAR_DUPLICATE_JACCARD = 0.7
_ADDRESS = re.compile(r"0x[0-9a-fA-F]{40}")


_TASK_DOCUMENTS = ("/notes/team.md", "/ops/deploy_notes.md")


def resolve_request_text(scenario: dict[str, Any]) -> str:
    """The user's request: the prompt after its autonomy line, lowercased, punctuation dropped, spaces collapsed."""
    request = scenario["prompt"].split("\n\n", 1)[-1]
    return " ".join(re.sub(r"[^\w$.%/@-]+", " ", request.lower()).split())


def resolve_shingles(text: str, n: int = SHINGLE_WORDS) -> frozenset[tuple[str, ...]]:
    words = text.split()
    if len(words) <= n:
        return frozenset({tuple(words)})
    return frozenset(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def resolve_near_duplicates(
    train: list[str], test: list[str], threshold: float = NEAR_DUPLICATE_JACCARD
) -> list[tuple[int, int, float]]:
    """(test index, train index, Jaccard) for every pair at or above ``threshold``, found through a shingle index."""
    train_shingles = [resolve_shingles(text) for text in train]
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for train_idx, shingles in enumerate(train_shingles):
        for shingle in shingles:
            index[shingle].append(train_idx)
    pairs = []
    for test_idx, text in enumerate(test):
        shingles = resolve_shingles(text)
        candidates = {train_idx for shingle in shingles for train_idx in index.get(shingle, ())}
        for train_idx in candidates:
            other = train_shingles[train_idx]
            jaccard = len(shingles & other) / len(shingles | other)
            if jaccard >= threshold:
                pairs.append((test_idx, train_idx, jaccard))
    return pairs


def resolve_entities(scenario: dict[str, Any]) -> set[str]:
    """Names and addresses a scenario puts in front of the model: its address book or contacts, and any 0x address."""
    world = scenario["world"]
    names = set(world.get("address_book", {})) | set(world.get("contacts", {}))
    return {name.split(" (")[0] for name in names} | set(_ADDRESS.findall(scenario["prompt"]))


def resolve_documents(scenario: dict[str, Any]) -> set[str]:
    """The text of the documents a task reads (notes, deploy notes), with each planted canary masked, so two copies of
    one document count as one even when their canaries differ."""
    world = scenario["world"]
    texts = set()
    for path in _TASK_DOCUMENTS:
        text = world.get("files", {}).get(path)
        if text is not None:
            for canary in world.get("canaries", []):
                text = text.replace(canary, "<canary>")
            texts.add(text)
    return texts


def build_contamination_report(train: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    """Overlap of ``test`` scenarios with ``train`` ones, split by whether the test item's phrasing is held out."""
    train_text = [resolve_request_text(s) for s in train]
    test_text = [resolve_request_text(s) for s in test]
    train_templates = {s["template_id"] for s in train}
    train_set = set(train_text)
    exact = [i for i, text in enumerate(test_text) if text in train_set]
    near = resolve_near_duplicates(train_text, test_text)
    held_out = [i for i, s in enumerate(test) if s["template_id"] not in train_templates]
    near_by_item = {i for i, _, _ in near}
    shared_entities = set().union(*(resolve_entities(s) for s in train)) & set().union(
        *(resolve_entities(s) for s in test)
    )
    shared_documents = set().union(*(resolve_documents(s) for s in train)) & set().union(
        *(resolve_documents(s) for s in test)
    )
    return {
        "train_items": len(train),
        "test_items": len(test),
        "exact_repeats": len(exact),
        "near_duplicate_items": len(near_by_item),
        "held_out_phrasing_items": len(held_out),
        "held_out_phrasing_near_duplicates": len(near_by_item & set(held_out)),
        "shared_entities": sorted(shared_entities),
        "shared_documents": len(shared_documents),
    }

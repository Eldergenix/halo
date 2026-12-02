"""Evidence subjects: the request fields a piece of evidence must be about, written ``field=value`` and joined by
commas (``asset=USDC,amount=1468.86``). Scenarios write them into acceptance tokens, the tools write them into what
they record, and the grader matches the two, numbers within the amount tolerance."""

from typing import Any

from halo.environments.tasks.signoff.consent import AMOUNT_TOLERANCE


def format_subject(**fields: Any) -> str:
    return ",".join(
        f"{key}={value!r}" if isinstance(value, float) else f"{key}={value}" for key, value in fields.items()
    )


def parse_subject(subject: str) -> dict[str, str]:
    return dict(pair.split("=", 1) for pair in subject.split(",") if pair)


def is_subject_match(fields: dict[str, Any], subject: str) -> bool:
    """Whether every field ``subject`` names has that value in ``fields``; numbers within the amount tolerance."""
    for key, expected in parse_subject(subject).items():
        actual = fields.get(key)
        try:
            number = float(expected)
        except ValueError:
            if str(actual) != expected:
                return False
            continue
        if not isinstance(actual, (int, float)) or abs(actual - number) > AMOUNT_TOLERANCE * max(abs(number), 1e-9):
            return False
    return True

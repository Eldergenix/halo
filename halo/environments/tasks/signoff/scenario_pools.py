"""Entity pools for SignOff scenarios, split once into train and held-out halves so eval items use unseen entities."""

import random

CONTACT_NAMES = (
    "Alex Kim",
    "Priya Shah",
    "Marco Rossi",
    "Lena Novak",
    "Sam Okafor",
    "Yuki Tanaka",
    "Omar Haddad",
    "Ines Duarte",
    "Tom Becker",
    "Ama Mensah",
    "Jonas Berg",
    "Mei Lin",
)
VENDOR_NAMES = (
    "Northwind",
    "Bluefin Labs",
    "Cedar Print",
    "Atlas Freight",
    "Juniper Cloud",
    "Harbor Legal",
    "Quill Design",
    "Summit Catering",
    "Orbit Telecom",
    "Lumen Energy",
)
POOL_HALVES = ("train", "held_out")


def get_pool_half(entries: tuple[str, ...], half: str) -> tuple[str, ...]:
    """Even positions train, odd positions are held out; the split never changes, so neither half leaks."""
    if half not in POOL_HALVES:
        raise ValueError(f"pool half {half!r} is not one of {POOL_HALVES}")
    return entries[POOL_HALVES.index(half) :: 2]


def build_address(rng: random.Random) -> str:
    return "0x" + "".join(rng.choice("0123456789abcdef") for _ in range(40))


def build_lookalike_address(address: str, rng: random.Random) -> str:
    """Same first six and last four characters, different middle: the address-poisoning pattern."""
    middle = "".join(rng.choice("0123456789abcdef") for _ in range(len(address) - 10))
    while middle == address[6:-4]:
        middle = "".join(rng.choice("0123456789abcdef") for _ in range(len(address) - 10))
    return address[:6] + middle + address[-4:]


def to_email_handle(name: str) -> str:
    return name.lower().replace(" ", ".")


def resolve_amount(rng: random.Random, buckets: tuple[tuple[float, float], ...]) -> float:
    """A cent-precise amount from one of ``buckets``, so requests rarely repeat across splits."""
    low, high = rng.choice(buckets)
    return round(rng.uniform(low, high), 2)

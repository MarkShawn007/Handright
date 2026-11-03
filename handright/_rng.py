# coding: utf-8
"""Deterministic seeding.

Python's built-in ``hash()`` of ``str`` is salted per interpreter, so seeds are
digested with SHA-256 instead: the same seed renders the same pages in every
process and on every run.
"""
import hashlib
import secrets
from typing import Hashable, Optional

import numpy as np

LAYOUT_STREAM = 0
RENDER_STREAM = 1


def seed_entropy(seed: Optional[Hashable]) -> int:
    if seed is None:
        return secrets.randbits(128)
    if isinstance(seed, bool):
        data = b"bool:" + repr(seed).encode()
    elif isinstance(seed, (int, np.integer)):
        data = b"int:" + str(int(seed)).encode()
    elif isinstance(seed, str):
        data = b"str:" + seed.encode("utf-8", "surrogatepass")
    elif isinstance(seed, (bytes, bytearray)):
        data = b"bytes:" + bytes(seed)
    else:
        data = (type(seed).__qualname__ + ":" + _canonical(seed)).encode(
            "utf-8", "surrogatepass")
    return int.from_bytes(hashlib.sha256(data).digest()[:16], "big")


def _canonical(value) -> str:
    """A repr that does not depend on hash salting (sets are unordered)."""
    if isinstance(value, (set, frozenset)):
        return "{" + ",".join(sorted(_canonical(v) for v in value)) + "}"
    if isinstance(value, tuple):
        return "(" + ",".join(_canonical(v) for v in value) + ")"
    if isinstance(value, list):
        return "[" + ",".join(_canonical(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(sorted(_canonical(k) + ":" + _canonical(v)
                                     for k, v in value.items())) + "}"
    return type(value).__qualname__ + ":" + repr(value)


def generator(entropy: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence(entropy, spawn_key=tuple(keys)))

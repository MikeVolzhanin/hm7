"""Utility helpers."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable


_NBSP_RE = re.compile(r"\u00a0")


def normalize_text(text: str) -> str:
    """Normalize a text string from the dataset.

    - Converts non-breaking spaces to spaces.
    - Strips leading/trailing whitespace.

    Args:
        text: Input text.

    Returns:
        Normalized text.
    """

    if text is None:
        return ""
    s = str(text).replace("\u00a0", " ").replace("\xa0", " ")
    return s.strip()


def normalize_lower(text: str) -> str:
    """Lower-case normalization wrapper."""

    return normalize_text(text).lower()


def stable_split_is_test(index: int, seed: int, test_fraction: float) -> bool:
    """Deterministically assign an example to test split.

    Uses a stable hash so results are repeatable across runs.

    Args:
        index: Global row index.
        seed: Random seed.
        test_fraction: Fraction in (0, 1).

    Returns:
        True if the record should go to test split.
    """

    key = f"{seed}:{index}".encode("utf-8")
    h = hashlib.md5(key).hexdigest()[:8]
    val = int(h, 16) / 0xFFFFFFFF
    return val < test_fraction


def batched(iterable: Iterable[str], batch_size: int) -> Iterable[list[str]]:
    """Yield items from an iterable in lists of size up to batch_size."""

    batch: list[str] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

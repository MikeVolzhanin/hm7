"""Target construction: infer junior/middle/senior labels.

The HH.ru export often does not provide a clean level label.
We infer it heuristically from:
- desired role title (strong signals: senior/middle/junior),
- fallback to total experience in years.

This is noisy by nature; PoC includes analysis of error sources in README.
"""

from __future__ import annotations

import re

from .parsing import safe_isnan
from .utils import normalize_lower


_SEN_RE = re.compile(
    r"\b("
    r"senior|ведущ(ий|ая)|старш(ий|ая)|lead|team\s*lead|тим\s*лид|"
    r"главн(ый|ая)|архитектор"
    r")\b",
    flags=re.IGNORECASE,
)
_MID_RE = re.compile(r"\b(middle|мидл)\b", flags=re.IGNORECASE)
_JUN_RE = re.compile(
    r"\b(junior|младш(ий|ая)|стаж(е|ё)р|intern|trainee)\b",
    flags=re.IGNORECASE,
)

CLASSES = ("junior", "middle", "senior")


def infer_level_from_title(title: str) -> str | None:
    """Infer level from the desired role title."""

    t = normalize_lower(title)
    if _SEN_RE.search(t):
        return "senior"
    if _MID_RE.search(t):
        return "middle"
    if _JUN_RE.search(t):
        return "junior"
    return None


def infer_level_from_experience(exp_years: float) -> str | None:
    """Infer level from total experience in years."""

    if safe_isnan(exp_years):
        return None
    if exp_years < 2:
        return "junior"
    if exp_years <= 5:
        return "middle"
    return "senior"


def make_label(desired_role: str, exp_years: float) -> str | None:
    """Create target label y for a resume.

    Preference order:
        1) explicit level markers in title
        2) fallback to experience thresholds

    A small guard is applied:
        - 'senior' with <2 years becomes 'middle'

    Args:
        desired_role: Desired role title.
        exp_years: Total experience in years.

    Returns:
        One of ('junior', 'middle', 'senior') or None if cannot be inferred.
    """

    by_title = infer_level_from_title(desired_role)
    if by_title is not None:
        if by_title == "senior" and (not safe_isnan(exp_years)) and exp_years < 2:
            return "middle"
        return by_title

    return infer_level_from_experience(exp_years)

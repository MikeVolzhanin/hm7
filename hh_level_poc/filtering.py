"""Filtering logic: identify developer resumes.

This is heuristic. For PoC we aim for high precision (fewer false positives),
while keeping a reasonable recall.
"""

from __future__ import annotations

import re

from .utils import normalize_lower


_DEV_POS_RE = re.compile(
    r"\b("
    r"разработчик|программист|developer|software\s+engineer|"
    r"backend|front\s*end|frontend|full\s*stack|fullstack|web\s+developer|"
    r"mobile\s+developer|android\s+developer|ios\s+developer|"
    r"1c\s*разработчик|разработчик\s*1с|"
    r"python|java(?!\s*script)|javascript|typescript|kotlin|swift|"
    r"c\#|c\+\+|golang|\bgo\b|php|ruby|scala|rust|"
    r"react|vue|angular|django|flask|spring|\.net|node\.?js|"
    r"postgres|postgresql|mysql|mssql|redis|kafka"
    r")\b",
    flags=re.IGNORECASE,
)

_DEV_NEG_RE = re.compile(
    r"\b("
    r"системн(ый|ого)\s+администратор|администратор\b|"
    r"сетев(ой|ого)\s+инженер|it\s*инженер|"
    r"инженер\s+сервисного\s+центра|сервисный\s+инженер|"
    r"техподдержк|help\s*desk|служба\s+поддержки|"
    r"монтаж|скуд|видеонаблюден|охран|безопасност|"
    r"сисадмин|system\s+administrator"
    r")\b",
    flags=re.IGNORECASE,
)

_STRONG_DEV_RE = re.compile(
    r"\b(разработчик|программист|developer|software\s+engineer)\b",
    flags=re.IGNORECASE,
)


def is_developer(desired_role: str, experience_text: str) -> bool:
    """Heuristically decide whether a resume is for a developer.

    Args:
        desired_role: Desired position title.
        experience_text: Resume experience/skills text block.

    Returns:
        True if this looks like a developer resume.
    """

    title = normalize_lower(desired_role)
    text = normalize_lower(experience_text)
    blob = f"{title} {text}"

    # If it explicitly says developer/programmer, accept.
    if _STRONG_DEV_RE.search(title):
        return True

    pos = bool(_DEV_POS_RE.search(blob))
    neg = bool(_DEV_NEG_RE.search(blob))

    # Prefer precision: require positive signal, and do not accept "pure" negatives.
    if not pos:
        return False

    # If both positive and negative are present, keep only if title is dev-like.
    if neg and not _STRONG_DEV_RE.search(blob):
        return False

    return True

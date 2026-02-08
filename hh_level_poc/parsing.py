"""Parsing utilities for semi-structured fields."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .utils import normalize_lower, normalize_text


_AGE_RE = re.compile(r"(\d+)\s*год", flags=re.IGNORECASE)
_EXP_TOTAL_RE = re.compile(
    r"опыт\s+работы\s+(\d+)\s+лет(?:\s+(\d+)\s+месяц)?",
    flags=re.IGNORECASE,
)


def parse_age(sex_age: str) -> float:
    """Extract age (years) from the 'Пол, возраст' column."""

    s = normalize_lower(sex_age)
    m = _AGE_RE.search(s)
    return float(m.group(1)) if m else float("nan")


def parse_salary_rub(salary: str) -> float:
    """Extract numeric salary in RUB from the 'ЗП' column.

    Examples:
        '60 000 руб.' -> 60000
        '27\u00a0000 руб.' -> 27000

    Returns NaN if parsing fails.
    """

    s = normalize_lower(salary)
    if not s:
        return float("nan")

    s = s.replace("руб.", "").replace("руб", "")
    digits = re.sub(r"[^0-9]", "", s)
    return float(digits) if digits else float("nan")


def parse_exp_years(experience_text: str) -> float:
    """Extract total experience (years) from the experience text."""

    s = normalize_lower(experience_text)
    m = _EXP_TOTAL_RE.search(s)
    if not m:
        return float("nan")

    years = int(m.group(1))
    months = int(m.group(2)) if m.group(2) else 0
    return years + months / 12.0


@dataclass(frozen=True)
class LocationFlags:
    """Flags extracted from 'Город' column."""

    city: str
    relocation: str  # yes/no/unknown
    business_trips: str  # yes/no/unknown


def parse_location_flags(city_field: str) -> LocationFlags:
    """Parse city and mobility flags from the 'Город' field.

    The field often looks like:
        'Сочи , не готов к переезду , готов к командировкам'

    Returns:
        LocationFlags with city and coarse flags.
    """

    raw = normalize_text(city_field)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    city = parts[0] if parts else ""

    s = normalize_lower(raw)

    relocation = "unknown"
    if "готов к переезду" in s:
        relocation = "yes"
    if "не готов к переезду" in s:
        relocation = "no"

    trips = "unknown"
    if "готов к командировкам" in s:
        trips = "yes"
    if "не готов к командировкам" in s:
        trips = "no"

    return LocationFlags(city=city, relocation=relocation, business_trips=trips)


def safe_isnan(x: float) -> bool:
    """Safe isnan check that works for plain floats."""

    try:
        return bool(np.isnan(x))
    except Exception:
        return False

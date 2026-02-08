"""Feature engineering.

For large files we avoid building a full vocabulary. Instead we:
- create a single text field composed of:
    * raw text (desired role + experience text),
    * engineered tokens (salary/age/experience bins, city, mobility flags).
- vectorize it using HashingVectorizer (streaming-friendly).

This provides a strong baseline for a PoC.
"""

from __future__ import annotations

import re

from .parsing import LocationFlags, safe_isnan
from .utils import normalize_text


_LEVEL_MARKERS_RE = re.compile(
    r"\b("
    r"junior|middle|senior|intern|trainee|"
    r"младш(ий|ая)|стаж(е|ё)р|старш(ий|ая)|ведущ(ий|ая)|"
    r"lead|team\s*lead|тим\s*лид|архитектор"
    r")\b",
    flags=re.IGNORECASE,
)


def _bin_salary(salary_rub: float) -> str:
    if safe_isnan(salary_rub):
        return "unknown"
    x = salary_rub
    if x < 50_000:
        return "lt_50k"
    if x < 100_000:
        return "50_100k"
    if x < 150_000:
        return "100_150k"
    if x < 200_000:
        return "150_200k"
    return "ge_200k"


def _bin_age(age: float) -> str:
    if safe_isnan(age):
        return "unknown"
    if age < 23:
        return "lt_23"
    if age < 28:
        return "23_27"
    if age < 35:
        return "28_34"
    if age < 45:
        return "35_44"
    return "ge_45"


def _bin_exp(exp_years: float) -> str:
    if safe_isnan(exp_years):
        return "unknown"
    x = exp_years
    if x < 1:
        return "lt_1"
    if x < 2:
        return "1_2"
    if x < 4:
        return "2_4"
    if x < 7:
        return "4_7"
    if x < 10:
        return "7_10"
    return "ge_10"


def _city_token(city: str) -> str:
    city = normalize_text(city)
    city = city.replace(" ", "_")
    city = city.replace("-", "_")
    city = re.sub(r"[^0-9a-zA-Zа-яА-Я_]+", "", city)
    return city or "unknown"


def build_feature_text(
    desired_role: str,
    experience_text: str,
    location: LocationFlags,
    salary_rub: float,
    age: float,
    exp_years: float,
    strip_level_markers: bool,
    max_raw_chars: int = 6_000,
) -> str:
    """Build a single text representation for vectorization.

    Args:
        desired_role: Desired role title.
        experience_text: Long experience/skills text.
        location: Parsed LocationFlags.
        salary_rub: Parsed salary in RUB.
        age: Parsed age.
        exp_years: Parsed total experience years.
        strip_level_markers: If True, remove explicit level markers from raw text.
        max_raw_chars: Maximum characters of raw resume text to keep. This helps
            control RAM usage when storing evaluation samples.

    Returns:
        Feature string.
    """

    raw = f"{normalize_text(desired_role)}\n{normalize_text(experience_text)}"
    if strip_level_markers:
        raw = _LEVEL_MARKERS_RE.sub(" ", raw)

    if max_raw_chars > 0 and len(raw) > max_raw_chars:
        raw = raw[:max_raw_chars]

    tokens = [
        f"__CITY__{_city_token(location.city)}",
        f"__RELOC__{location.relocation}",
        f"__TRIPS__{location.business_trips}",
        f"__SALBIN__{_bin_salary(salary_rub)}",
        f"__AGEBIN__{_bin_age(age)}",
        f"__EXPBIN__{_bin_exp(exp_years)}",
    ]

    return " ".join(tokens) + " " + raw

"""Project configuration.

The dataset exported from HH.ru often contains:
- multiline fields (work experience),
- commas inside quoted strings,
- non-breaking spaces.

This project reads the CSV in chunks and extracts a small set of columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class Columns:
    """Column names expected in the HH.ru CSV export."""

    sex_age: str = "Пол, возраст"
    salary: str = "ЗП"
    desired_role: str = "Ищет работу на должность:"
    city: str = "Город"
    experience_text: str = "Опыт (двойное нажатие для полной версии)"


@dataclass(frozen=True)
class RunConfig:
    """Runtime configuration for the PoC."""

    csv_path: Path
    out_dir: Path

    columns: Columns = Columns()

    chunk_size: int = 50_000
    test_fraction: float = 0.2
    max_test_samples: int = 20_000  # keep evaluation set bounded in RAM

    # Text handling
    # HH resumes can contain very long multi-line experience blocks.
    # We truncate raw text to keep evaluation samples bounded in RAM.
    max_raw_chars: int = 6_000

    # HashingVectorizer
    n_features: int = 2**20  # ~1M features

    random_seed: int = 42

    # Read options
    encoding: str = "utf-8"
    engine: str = "c"  # try C engine first, fallback happens in code
    limit_rows: int | None = None  # for quick local PoC runs

    def required_usecols(self) -> Sequence[str]:
        """Return the list of required columns to read from the CSV."""

        return [
            self.columns.sex_age,
            self.columns.salary,
            self.columns.desired_role,
            self.columns.city,
            self.columns.experience_text,
        ]

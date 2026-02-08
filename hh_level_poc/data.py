"""Data loading in a streaming fashion."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Tuple

import pandas as pd

from .config import RunConfig
from .featurize import build_feature_text
from .filtering import is_developer
from .labeling import make_label
from .parsing import (
    parse_age,
    parse_exp_years,
    parse_location_flags,
    parse_salary_rub,
    safe_isnan,
)
from .utils import normalize_text


LOGGER = logging.getLogger(__name__)


@dataclass
class StreamStats:
    """Counters collected during streaming."""

    rows_total: int = 0
    rows_dev: int = 0
    rows_labeled: int = 0
    rows_skipped_no_label: int = 0
    rows_skipped_not_dev: int = 0

    y_counts: Dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.y_counts is None:
            self.y_counts = {}


def _normalize_colname(name: str) -> str:
    return normalize_text(name).lstrip("\ufeff").strip().lower()


def resolve_usecols(csv_path: Path, cfg: RunConfig) -> Dict[str, str]:
    """Resolve required column names in case of BOM/spacing differences."""

    header = pd.read_csv(
        csv_path,
        nrows=0,
        encoding=cfg.encoding,
        engine=cfg.engine,
    )
    existing = { _normalize_colname(c): c for c in header.columns }

    mapping: Dict[str, str] = {}
    for required in cfg.required_usecols():
        key = _normalize_colname(required)
        if key in existing:
            mapping[required] = existing[key]
        else:
            raise KeyError(
                f"Required column not found: '{required}'. "
                f"Available columns: {list(header.columns)[:20]}..."
            )
    return mapping


def iter_labeled_developer_samples(
    cfg: RunConfig,
    strip_level_markers: bool,
) -> Tuple[Iterator[Tuple[int, str, str]], StreamStats]:
    """Stream labeled samples (developer resumes only).

    Args:
        cfg: RunConfig instance.
        strip_level_markers: If True, remove explicit level markers from raw text.

    Returns:
        (iterator, stats) where iterator yields (global_index, feature_text, y).
    """

    stats = StreamStats()
    col_map = resolve_usecols(cfg.csv_path, cfg)

    usecols = [col_map[c] for c in cfg.required_usecols()]
    dtype = {c: "string" for c in usecols}

    def _reader() -> Iterator[pd.DataFrame]:
        """Yield chunks, with a fallback on engine/encoding."""

        try:
            yield from pd.read_csv(
                cfg.csv_path,
                usecols=usecols,
                dtype=dtype,
                chunksize=cfg.chunk_size,
                encoding=cfg.encoding,
                engine=cfg.engine,
                on_bad_lines="skip",
                low_memory=True,
            )
            return
        except UnicodeDecodeError:
            if cfg.encoding.lower() != "cp1251":
                LOGGER.warning("UTF-8 decode failed, retrying with cp1251...")
                yield from pd.read_csv(
                    cfg.csv_path,
                    usecols=usecols,
                    dtype=dtype,
                    chunksize=cfg.chunk_size,
                    encoding="cp1251",
                    engine=cfg.engine,
                    on_bad_lines="skip",
                    low_memory=True,
                )
                return
            raise
        except Exception as exc:
            # fallback to python engine (more tolerant but slower)
            if cfg.engine != "python":
                LOGGER.warning(
                    "CSV read failed with engine='%s'. Falling back to engine='python'. "
                    "Error: %s",
                    cfg.engine,
                    exc,
                )
                yield from pd.read_csv(
                    cfg.csv_path,
                    usecols=usecols,
                    dtype=dtype,
                    chunksize=cfg.chunk_size,
                    encoding=cfg.encoding,
                    engine="python",
                    on_bad_lines="skip",
                    low_memory=True,
                )
                return
            raise

    def _iter() -> Iterator[Tuple[int, str, str]]:
        global_index = 0
        emitted = 0

        for chunk in _reader():
            if cfg.limit_rows is not None and global_index >= cfg.limit_rows:
                break

            # Rename to canonical names for downstream code.
            chunk = chunk.rename(columns={v: k for k, v in col_map.items()})

            for _, row in chunk.iterrows():
                stats.rows_total += 1

                desired_role = row.get(cfg.columns.desired_role, "") or ""
                exp_text = row.get(cfg.columns.experience_text, "") or ""

                if not is_developer(desired_role, exp_text):
                    stats.rows_skipped_not_dev += 1
                    global_index += 1
                    continue

                stats.rows_dev += 1

                age = parse_age(row.get(cfg.columns.sex_age, "") or "")
                salary = parse_salary_rub(row.get(cfg.columns.salary, "") or "")
                exp_years = parse_exp_years(exp_text)
                loc = parse_location_flags(row.get(cfg.columns.city, "") or "")

                y = make_label(desired_role, exp_years)
                if y is None:
                    stats.rows_skipped_no_label += 1
                    global_index += 1
                    continue

                stats.rows_labeled += 1
                stats.y_counts[y] = stats.y_counts.get(y, 0) + 1

                feat_text = build_feature_text(
                    desired_role=desired_role,
                    experience_text=exp_text,
                    location=loc,
                    salary_rub=salary,
                    age=age,
                    exp_years=exp_years,
                    strip_level_markers=strip_level_markers,
                    max_raw_chars=cfg.max_raw_chars,
                )

                yield global_index, feat_text, y
                emitted += 1
                global_index += 1

                if cfg.limit_rows is not None and global_index >= cfg.limit_rows:
                    break

        LOGGER.info("Stream finished. Emitted %d labeled developer samples.", emitted)

    return _iter(), stats

"""Command-line interface for the PoC project."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import RunConfig
from .modeling import train_poc


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""

    parser = argparse.ArgumentParser(
        prog="hh-level-poc",
        description=(
            "PoC: train a classifier to predict developer level "
            "(junior/middle/senior) from HH.ru resume CSV."
        ),
    )
    parser.add_argument(
        "--csv",
        required=True,
        type=Path,
        help="Path to hh.csv (can be large, e.g. ~700MB).",
    )
    parser.add_argument(
        "--out",
        default=Path("."),
        type=Path,
        help="Output directory for artifacts/ and reports/ (default: current dir).",
    )
    parser.add_argument(
        "--chunk-size",
        default=50_000,
        type=int,
        help="CSV chunk size (default: 50000).",
    )
    parser.add_argument(
        "--test-fraction",
        default=0.2,
        type=float,
        help="Fraction of records used for test split (default: 0.2).",
    )
    parser.add_argument(
        "--max-test-samples",
        default=20_000,
        type=int,
        help="Maximum number of test samples kept in RAM (default: 20000).",
    )
    parser.add_argument(
        "--max-raw-chars",
        default=6_000,
        type=int,
        help=(
            "Max characters of raw resume text kept per sample (default: 6000). "
            "Helps control RAM usage for large files."
        ),
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        help="CSV encoding (default: utf-8). If fails, cp1251 will be tried.",
    )
    parser.add_argument(
        "--engine",
        default="c",
        choices=["c", "python"],
        help="pandas CSV engine (default: c). If fails, fallback to python.",
    )
    parser.add_argument(
        "--n-features",
        default=2**20,
        type=int,
        help="HashingVectorizer n_features (default: 2**20).",
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--limit-rows",
        default=None,
        type=int,
        help="Optional cap on processed rows for quick runs (default: None).",
    )
    parser.add_argument(
        "--run-anti-leak",
        action="store_true",
        help=(
            "Also run an 'anti-leak' experiment where explicit level markers "
            "(junior/middle/senior/старший/ведущий...) are removed from text."
        ),
    )
    return parser


def main() -> None:
    """CLI entrypoint."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args = build_parser().parse_args()
    cfg = RunConfig(
        csv_path=args.csv,
        out_dir=args.out,
        chunk_size=args.chunk_size,
        test_fraction=args.test_fraction,
        max_test_samples=args.max_test_samples,
        max_raw_chars=args.max_raw_chars,
        n_features=args.n_features,
        random_seed=args.seed,
        encoding=args.encoding,
        engine=args.engine,
        limit_rows=args.limit_rows,
    )

    logging.info("Starting training (full mode)...")
    train_poc(cfg, strip_level_markers=False)

    if args.run_anti_leak:
        logging.info("Starting training (anti-leak mode)...")
        train_poc(cfg, strip_level_markers=True)


if __name__ == "__main__":
    main()

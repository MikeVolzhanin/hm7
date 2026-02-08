"""Model training and evaluation.

This module implements a streaming-friendly proof of concept:

- reads large HH.ru CSV exports in chunks,
- heuristically filters developer resumes and infers a noisy target label
  (junior/middle/senior),
- trains a linear classifier using HashingVectorizer + SGDClassifier.partial_fit,
- evaluates on a bounded in-RAM test set and saves reports/plots.

Notes
-----
SGDClassifier.partial_fit does not support class_weight='balanced'. To still
handle class imbalance, we perform a lightweight first pass to estimate label
counts in the training partition and compute static weights using the same
formula as scikit-learn's 'balanced' heuristic.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from .config import RunConfig
from .data import StreamStats, iter_labeled_developer_samples
from .labeling import CLASSES
from .utils import stable_split_is_test


LOGGER = logging.getLogger(__name__)


@dataclass
class TrainResult:
    """Training outputs."""

    model_path: Path
    metrics_path: Path
    report_txt_path: Path
    confusion_png_path: Path
    class_balance_png_path: Path

    metrics: Dict[str, float]
    y_counts: Dict[str, int]
    n_train: int
    n_test: int


def _ensure_dir(path: Path) -> None:
    """Create a directory if it does not exist."""

    path.mkdir(parents=True, exist_ok=True)


def _plot_class_balance(y_counts: Dict[str, int], out_path: Path) -> None:
    """Save a class balance bar plot."""

    order = list(CLASSES)
    counts = [y_counts.get(c, 0) for c in order]

    plt.figure()
    plt.bar(order, counts)
    plt.title("Class balance (developer resumes)")
    plt.xlabel("Level")
    plt.ylabel("Count")

    total = sum(counts) or 1
    for i, v in enumerate(counts):
        pct = v / total * 100.0
        plt.text(i, v, f"{v}\n({pct:.1f}%)", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_confusion(cm: np.ndarray, out_path: Path) -> None:
    """Save a confusion matrix heatmap."""

    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion matrix")
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=0)
    plt.yticks(range(len(CLASSES)), CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("True")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _balanced_class_weights(train_counts: Dict[str, int]) -> Dict[str, float]:
    """Compute sklearn-like 'balanced' class weights.

    The heuristic is:
        w_c = n_samples / (n_classes * n_samples_c)

    Args:
        train_counts: Label counts observed in the training partition.

    Returns:
        Mapping from class label to its weight.
    """

    n_samples = sum(train_counts.get(c, 0) for c in CLASSES)
    n_classes = len(CLASSES)

    if n_samples <= 0:
        return {c: 1.0 for c in CLASSES}

    weights: Dict[str, float] = {}
    for c in CLASSES:
        cnt = train_counts.get(c, 0)
        if cnt <= 0:
            weights[c] = 1.0
        else:
            weights[c] = float(n_samples) / (float(n_classes) * float(cnt))
    return weights


def _first_pass_counts_and_test_set(
    cfg: RunConfig,
    strip_level_markers: bool,
) -> Tuple[Dict[str, int], List[str], List[str], StreamStats]:
    """First pass: estimate train label distribution and collect a test set.

    We keep the test set bounded using reservoir sampling.

    Args:
        cfg: Run configuration.
        strip_level_markers: Whether to remove explicit level markers from text.

    Returns:
        (train_counts, x_test, y_test, stats)
    """

    iterator, stats = iter_labeled_developer_samples(
        cfg=cfg,
        strip_level_markers=strip_level_markers,
    )

    rng = np.random.default_rng(cfg.random_seed)
    train_counts: Dict[str, int] = {c: 0 for c in CLASSES}

    x_test: List[str] = []
    y_test: List[str] = []
    n_test_seen = 0

    pbar = tqdm(desc="Pass 1/2: scanning", unit="row")
    for idx, feat_text, y in iterator:
        pbar.update(1)
        if stable_split_is_test(idx, cfg.random_seed, cfg.test_fraction):
            n_test_seen += 1
            if len(x_test) < cfg.max_test_samples:
                x_test.append(feat_text)
                y_test.append(y)
            else:
                j = int(rng.integers(0, n_test_seen))
                if j < cfg.max_test_samples:
                    x_test[j] = feat_text
                    y_test[j] = y
        else:
            train_counts[y] = train_counts.get(y, 0) + 1

    pbar.close()

    if not x_test:
        raise RuntimeError(
            "Test set is empty. Increase input size or raise test_fraction."
        )

    return train_counts, x_test, y_test, stats


def train_poc(cfg: RunConfig, strip_level_markers: bool) -> TrainResult:
    """Train a streaming baseline model and evaluate on a bounded test set.

    Args:
        cfg: Run configuration.
        strip_level_markers: If True, remove explicit level markers from raw text
            to reduce label leakage (anti-leak test).

    Returns:
        TrainResult containing artifact paths and key metrics.
    """

    _ensure_dir(cfg.out_dir)
    artifacts_dir = cfg.out_dir / "artifacts"
    reports_dir = cfg.out_dir / "reports"
    _ensure_dir(artifacts_dir)
    _ensure_dir(reports_dir)

    # Pass 1: estimate label distribution in the *training* split and
    # collect a bounded evaluation set.
    train_counts, x_test, y_test, stats = _first_pass_counts_and_test_set(
        cfg=cfg,
        strip_level_markers=strip_level_markers,
    )
    class_weights = _balanced_class_weights(train_counts)
    LOGGER.info("Computed class weights: %s", class_weights)

    # Model: HashingVectorizer is stateless -> streaming-friendly.
    vectorizer = HashingVectorizer(
        n_features=cfg.n_features,
        alternate_sign=False,
        norm="l2",
        lowercase=True,
    )
    classifier = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        penalty="l2",
        class_weight=class_weights,
        random_state=cfg.random_seed,
    )

    # For serialization convenience. Training uses vectorizer/classifier directly.
    model = Pipeline([("vectorizer", vectorizer), ("clf", classifier)])

    # Pass 2: train on the training split only.
    iterator, _ = iter_labeled_developer_samples(
        cfg=cfg,
        strip_level_markers=strip_level_markers,
    )

    x_train_buf: List[str] = []
    y_train_buf: List[str] = []
    n_train = 0
    first_fit = True

    pbar = tqdm(desc="Pass 2/2: training", unit="row")
    for idx, feat_text, y in iterator:
        pbar.update(1)
        if stable_split_is_test(idx, cfg.random_seed, cfg.test_fraction):
            continue

        x_train_buf.append(feat_text)
        y_train_buf.append(y)

        if len(x_train_buf) >= 10_000:
            X = vectorizer.transform(x_train_buf)
            if first_fit:
                classifier.partial_fit(X, y_train_buf, classes=list(CLASSES))
                first_fit = False
            else:
                classifier.partial_fit(X, y_train_buf)
            n_train += len(x_train_buf)
            x_train_buf.clear()
            y_train_buf.clear()

    if x_train_buf:
        X = vectorizer.transform(x_train_buf)
        if first_fit:
            classifier.partial_fit(X, y_train_buf, classes=list(CLASSES))
        else:
            classifier.partial_fit(X, y_train_buf)
        n_train += len(x_train_buf)

    pbar.close()

    # Evaluate
    X_test = vectorizer.transform(x_test)
    y_pred = classifier.predict(X_test)

    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))

    cm = confusion_matrix(y_test, y_pred, labels=list(CLASSES))
    report = classification_report(y_test, y_pred, digits=3)

    metrics: Dict[str, float] = {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "n_train": float(n_train),
        "n_test": float(len(x_test)),
        "rows_total": float(stats.rows_total),
        "rows_dev": float(stats.rows_dev),
        "rows_labeled": float(stats.rows_labeled),
        "rows_skipped_not_dev": float(stats.rows_skipped_not_dev),
        "rows_skipped_no_label": float(stats.rows_skipped_no_label),
    }

    suffix = "anti_leak" if strip_level_markers else "full"
    model_path = artifacts_dir / f"model_{suffix}.joblib"
    metrics_path = reports_dir / f"metrics_{suffix}.json"
    report_txt_path = reports_dir / f"classification_report_{suffix}.txt"
    confusion_png_path = reports_dir / f"confusion_matrix_{suffix}.png"
    class_balance_png_path = reports_dir / f"class_balance_{suffix}.png"

    joblib.dump(
        {
            "model": model,
            "config": cfg,
            "strip_level_markers": strip_level_markers,
            "class_weights": class_weights,
        },
        model_path,
    )

    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8")
    report_txt_path.write_text(report, "utf-8")
    _plot_confusion(cm, confusion_png_path)
    _plot_class_balance(stats.y_counts, class_balance_png_path)

    LOGGER.info("Training done. macro_f1=%.4f weighted_f1=%.4f", macro_f1, weighted_f1)

    return TrainResult(
        model_path=model_path,
        metrics_path=metrics_path,
        report_txt_path=report_txt_path,
        confusion_png_path=confusion_png_path,
        class_balance_png_path=class_balance_png_path,
        metrics=metrics,
        y_counts=stats.y_counts,
        n_train=n_train,
        n_test=len(x_test),
    )

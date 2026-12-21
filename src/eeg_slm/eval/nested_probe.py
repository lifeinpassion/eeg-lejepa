"""Leakage-resistant binary LOSO probing for the EEG-LeJEPA revision.

The original probe used fixed, unstandardized features and reused evaluation
subjects for model-development choices. This module keeps feature extraction
fixed and performs all probe preprocessing and hyperparameter selection within
each outer training partition.

Confirmatory analyses should use one prespecified feature source and endpoint.
This module therefore implements binary probing only and never skips invalid
folds silently.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SelectionMetric = Literal["auc", "balanced_accuracy"]


@dataclass(frozen=True)
class NestedProbeConfig:
    """Configuration for nested, standardized binary LOSO probing."""

    c_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    selection_metric: SelectionMetric = "auc"
    max_iter: int = 5000
    class_weight: str | None = "balanced"
    solver: str = "liblinear"
    random_state: int = 42

    def __post_init__(self) -> None:
        if not self.c_grid or any(not np.isfinite(c) or c <= 0 for c in self.c_grid):
            raise ValueError("c_grid must contain finite, strictly positive values.")
        if len(set(self.c_grid)) != len(self.c_grid):
            raise ValueError("c_grid must not contain duplicate values.")
        if self.selection_metric not in ("auc", "balanced_accuracy"):
            raise ValueError(f"Unsupported selection metric: {self.selection_metric}")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive.")


@dataclass
class NestedProbeResult:
    """Complete nested-probe outputs, including model-selection traces."""

    folds: list[dict[str, Any]] = field(default_factory=list)
    inner_scores: list[dict[str, Any]] = field(default_factory=list)
    predictions: list[dict[str, Any]] = field(default_factory=list)

    def _values(self, key: str) -> np.ndarray:
        return np.asarray([row[key] for row in self.folds], dtype=np.float64)

    @property
    def mean_accuracy(self) -> float:
        return float(self._values("accuracy").mean())

    @property
    def std_accuracy(self) -> float:
        return float(self._values("accuracy").std(ddof=1))

    @property
    def std_balanced_accuracy(self) -> float:
        return float(self._values("balanced_accuracy").std(ddof=1))

    @property
    def mean_auc(self) -> float:
        return float(self._values("auc").mean())

    @property
    def std_auc(self) -> float:
        return float(self._values("auc").std(ddof=1))

    @property
    def mean_balanced_accuracy(self) -> float:
        return float(self._values("balanced_accuracy").mean())

    def summary(self) -> dict[str, Any]:
        if not self.folds:
            raise ValueError("Cannot summarize an empty nested-probe result.")
        return {
            "n_folds": len(self.folds),
            "mean_accuracy": self.mean_accuracy,
            "std_accuracy": self.std_accuracy,
            "mean_balanced_accuracy": self.mean_balanced_accuracy,
            "std_balanced_accuracy": self.std_balanced_accuracy,
            "mean_auc": self.mean_auc,
            "std_auc": self.std_auc,
        }


def _validate_inputs(
    features: np.ndarray, y: np.ndarray, subject_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.asarray(features, dtype=np.float64)
    y = np.asarray(y)
    subject_ids = np.asarray(subject_ids)
    if features.ndim != 2:
        raise ValueError(f"features must have shape (n_samples, n_features), got {features.shape}.")
    if y.ndim != 1 or subject_ids.ndim != 1:
        raise ValueError("y and subject_ids must be one-dimensional.")
    if not (len(features) == len(y) == len(subject_ids)):
        raise ValueError("features, y, and subject_ids must have the same number of samples.")
    if len(features) == 0 or features.shape[1] == 0:
        raise ValueError("features must be non-empty.")
    if not np.isfinite(features).all():
        raise ValueError("features contain NaN or infinite values.")
    if not np.issubdtype(y.dtype, np.integer) or not np.issubdtype(
        subject_ids.dtype, np.integer
    ):
        raise TypeError("y and subject_ids must contain integers.")
    y = y.astype(np.int64, copy=False)
    subject_ids = subject_ids.astype(np.int64, copy=False)
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("The revision nested probe requires binary labels coded as 0 and 1.")
    if len(np.unique(subject_ids)) < 3:
        raise ValueError("Nested LOSO requires at least three subjects.")
    return features, y, subject_ids


def _fit_binary_logistic(
    features: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    c: float,
    cfg: NestedProbeConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit scaling and logistic regression on train_mask only; predict eval_mask."""
    if len(np.unique(y[train_mask])) != 2:
        raise ValueError("Every probe training partition must contain both classes.")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train_mask])
    x_eval = scaler.transform(features[eval_mask])
    clf = LogisticRegression(
        C=c,
        class_weight=cfg.class_weight,
        solver=cfg.solver,
        max_iter=cfg.max_iter,
        random_state=cfg.random_state,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=ConvergenceWarning)
        clf.fit(x_train, y[train_mask])
    classes = clf.classes_.tolist()
    if classes != [0, 1]:
        raise ValueError(f"Unexpected fitted classes: {classes}.")
    probabilities = clf.predict_proba(x_eval)[:, 1]
    if not np.isfinite(probabilities).all():
        raise ValueError("The fitted probe produced non-finite probabilities.")
    predictions = clf.predict(x_eval).astype(np.int64, copy=False)
    return predictions, probabilities


def _selection_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    metric: SelectionMetric,
) -> float:
    if metric == "auc":
        if len(np.unique(y_true)) != 2:
            raise ValueError("AUC selection requires both classes in every inner-validation fold.")
        return float(roc_auc_score(y_true, y_score))
    return float(balanced_accuracy_score(y_true, y_pred))


def nested_binary_probe_loso(
    features: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    cfg: NestedProbeConfig | None = None,
) -> NestedProbeResult:
    """Run binary LOSO with inner subject-level selection of logistic-regression C.

    For each outer test subject, inner LOSO is restricted to the remaining
    subjects. Standardization is refit for every inner and outer training
    partition. Hyperparameter ties are resolved toward the smallest C (strongest
    regularization). No invalid fold is skipped.
    """
    cfg = cfg or NestedProbeConfig()
    features, y, subject_ids = _validate_inputs(features, y, subject_ids)
    subjects = np.unique(subject_ids)
    for subject in subjects:
        if len(np.unique(y[subject_ids == subject])) != 2:
            raise ValueError(
                f"Subject {subject} does not contain both classes; "
                "refusing to omit the fold or compute an invalid AUC."
            )
    result = NestedProbeResult()
    c_grid = tuple(sorted(cfg.c_grid))

    for outer_subject in subjects:
        outer_test = subject_ids == outer_subject
        outer_train = ~outer_test
        inner_subjects = subjects[subjects != outer_subject]
        per_c_scores: dict[float, list[float]] = {c: [] for c in c_grid}

        for inner_subject in inner_subjects:
            inner_valid = subject_ids == inner_subject
            inner_train = outer_train & ~inner_valid
            for c in c_grid:
                y_pred, y_score = _fit_binary_logistic(
                    features, y, inner_train, inner_valid, c, cfg
                )
                score = _selection_score(
                    y[inner_valid], y_pred, y_score, cfg.selection_metric
                )
                per_c_scores[c].append(score)
                result.inner_scores.append(
                    {
                        "outer_subject": int(outer_subject),
                        "inner_subject": int(inner_subject),
                        "C": c,
                        "selection_metric": cfg.selection_metric,
                        "score": score,
                        "n_train": int(inner_train.sum()),
                        "n_validation": int(inner_valid.sum()),
                    }
                )

        aggregates = {
            c: (float(np.mean(scores)), float(np.std(scores, ddof=1)))
            for c, scores in per_c_scores.items()
        }
        best_score = max(score for score, _ in aggregates.values())
        # c_grid is ascending; exact/near-exact ties retain the smallest C.
        selected_c = next(
            c
            for c, (score, _) in aggregates.items()
            if np.isclose(score, best_score, rtol=0, atol=1e-12)
        )
        selected_mean, selected_std = aggregates[selected_c]

        y_pred, y_score = _fit_binary_logistic(
            features, y, outer_train, outer_test, selected_c, cfg
        )
        test_indices = np.flatnonzero(outer_test)
        y_test = y[outer_test]
        result.folds.append(
            {
                "test_subject": int(outer_subject),
                "selected_C": selected_c,
                "inner_score_mean": selected_mean,
                "inner_score_std": selected_std,
                "n_train": int(outer_train.sum()),
                "n_test": int(outer_test.sum()),
                "n_train_positive": int(y[outer_train].sum()),
                "n_test_positive": int(y_test.sum()),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
                "auc": float(roc_auc_score(y_test, y_score)),
            }
        )
        for sample_index, truth, pred, score in zip(
            test_indices, y_test, y_pred, y_score, strict=True
        ):
            result.predictions.append(
                {
                    "sample_index": int(sample_index),
                    "test_subject": int(outer_subject),
                    "y_true": int(truth),
                    "y_pred": int(pred),
                    "y_score": float(score),
                }
            )

    return result

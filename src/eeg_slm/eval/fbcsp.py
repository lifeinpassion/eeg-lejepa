"""Leakage-resistant filter-bank CSP baseline for the revision.

Filtering is fixed and performed independently within each epoch. CSP, feature
standardization, and logistic-regression fitting are restricted to the applicable
training partition. Outer subject LOSO and deterministic inner subject folds
provide a common comparative protocol for conventional and learned baselines.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from mne.decoding import CSP
from scipy.signal import butter, sosfiltfilt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

DEFAULT_BANDS = tuple((float(low), float(low + 4)) for low in range(4, 40, 4))
DEFAULT_C_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


@dataclass(frozen=True)
class FBCSPConfig:
    """Frozen FBCSP and common inner-selection settings."""

    sfreq: float = 200.0
    bands_hz: tuple[tuple[float, float], ...] = DEFAULT_BANDS
    filter_order: int = 4
    csp_pairs: tuple[int, ...] = (2, 4)
    csp_regularization: str = "ledoit_wolf"
    covariance_estimation: str = "concat"
    component_order: str = "alternate"
    norm_trace: bool = False
    log_power: bool = True
    c_grid: tuple[float, ...] = DEFAULT_C_GRID
    class_weight: str | None = "balanced"
    solver: str = "liblinear"
    max_iter: int = 5000
    random_state: int = 42
    inner_splits: int = 3
    split_seed: int = 20261219

    def __post_init__(self) -> None:
        if not np.isfinite(self.sfreq) or self.sfreq <= 0:
            raise ValueError("sfreq must be finite and positive.")
        if not self.bands_hz:
            raise ValueError("At least one filter band is required.")
        for band in self.bands_hz:
            if len(band) != 2 or not all(np.isfinite(value) for value in band):
                raise ValueError(f"Invalid filter band: {band}")
            low, high = band
            if not 0 < low < high < self.sfreq / 2:
                raise ValueError(f"Filter band must lie within (0, Nyquist): {band}")
        if len(set(self.bands_hz)) != len(self.bands_hz):
            raise ValueError("Filter bands must be unique.")
        if self.filter_order <= 0 or self.max_iter <= 0:
            raise ValueError("filter_order and max_iter must be positive.")
        if not self.csp_pairs or any(pairs <= 0 for pairs in self.csp_pairs):
            raise ValueError("csp_pairs must contain positive integers.")
        if len(set(self.csp_pairs)) != len(self.csp_pairs):
            raise ValueError("csp_pairs must not contain duplicates.")
        if not self.c_grid or any(not np.isfinite(c) or c <= 0 for c in self.c_grid):
            raise ValueError("c_grid must contain finite, strictly positive values.")
        if len(set(self.c_grid)) != len(self.c_grid):
            raise ValueError("c_grid must not contain duplicates.")
        if self.inner_splits < 2:
            raise ValueError("At least two inner subject folds are required.")


@dataclass
class FBCSPResult:
    """Complete outer, inner, prediction, and fold-assignment traces."""

    folds: list[dict[str, Any]] = field(default_factory=list)
    inner_scores: list[dict[str, Any]] = field(default_factory=list)
    predictions: list[dict[str, Any]] = field(default_factory=list)
    assignments: dict[int, dict[int, int]] = field(default_factory=dict)

    def _values(self, key: str) -> np.ndarray:
        return np.asarray([row[key] for row in self.folds], dtype=np.float64)

    def summary(self) -> dict[str, Any]:
        if not self.folds:
            raise ValueError("Cannot summarize an empty FBCSP result.")
        return {
            "n_folds": len(self.folds),
            "mean_accuracy": float(self._values("accuracy").mean()),
            "std_accuracy": float(self._values("accuracy").std(ddof=1)),
            "mean_balanced_accuracy": float(self._values("balanced_accuracy").mean()),
            "std_balanced_accuracy": float(self._values("balanced_accuracy").std(ddof=1)),
            "mean_auc": float(self._values("auc").mean()),
            "std_auc": float(self._values("auc").std(ddof=1)),
        }


def make_inner_fold_assignments(
    subjects: np.ndarray,
    outer_subject: int,
    n_splits: int,
    seed: int,
) -> dict[int, int]:
    """Assign only outer-training subjects to common deterministic inner folds."""
    subjects = np.asarray(subjects, dtype=np.int64)
    training_subjects = np.array(sorted(set(subjects) - {int(outer_subject)}), dtype=np.int64)
    if len(training_subjects) < n_splits:
        raise ValueError("Each outer training set must contain at least n_splits subjects.")
    permuted = np.random.default_rng(seed).permutation(training_subjects)
    return {int(subject): int(index % n_splits) for index, subject in enumerate(permuted)}


def _validate_inputs(
    X: np.ndarray, y: np.ndarray, subject_ids: np.ndarray, cfg: FBCSPConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    subject_ids = np.asarray(subject_ids)
    if X.ndim != 3:
        raise ValueError(f"X must have shape (epochs, channels, times), got {X.shape}.")
    if y.ndim != 1 or subject_ids.ndim != 1:
        raise ValueError("y and subject_ids must be one-dimensional.")
    if not (len(X) == len(y) == len(subject_ids)) or len(X) == 0:
        raise ValueError("X, y, and subject_ids must have the same nonzero length.")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values.")
    if not np.issubdtype(y.dtype, np.integer) or not np.issubdtype(subject_ids.dtype, np.integer):
        raise TypeError("y and subject_ids must contain integers.")
    y = y.astype(np.int64, copy=False)
    subject_ids = subject_ids.astype(np.int64, copy=False)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("FBCSP revision evaluation requires binary labels coded as 0 and 1.")
    if len(np.unique(subject_ids)) < cfg.inner_splits + 1:
        raise ValueError("The cohort is too small for the requested outer/inner split.")
    if 2 * max(cfg.csp_pairs) > X.shape[1]:
        raise ValueError("Requested CSP components exceed the channel count.")
    for subject in np.unique(subject_ids):
        if len(np.unique(y[subject_ids == subject])) != 2:
            raise ValueError(f"Subject {int(subject)} does not contain both classes.")
    return X, y, subject_ids


def filter_bank(X: np.ndarray, cfg: FBCSPConfig) -> list[np.ndarray]:
    """Apply fixed filters independently to epochs; no cross-epoch operation."""
    filtered = []
    for low, high in cfg.bands_hz:
        sos = butter(
            cfg.filter_order,
            [low, high],
            btype="bandpass",
            fs=cfg.sfreq,
            output="sos",
        )
        band = sosfiltfilt(sos, X, axis=-1).astype(np.float32)
        if not np.isfinite(band).all():
            raise ValueError(f"Non-finite filtered output for band {(low, high)}.")
        filtered.append(band)
    return filtered


def _fit_csp_features(
    bands: list[np.ndarray],
    y: np.ndarray,
    train_positions: np.ndarray,
    eval_positions: np.ndarray,
    pairs: int,
    cfg: FBCSPConfig,
) -> tuple[np.ndarray, np.ndarray]:
    train_features = []
    eval_features = []
    for band in bands:
        csp = CSP(
            n_components=2 * pairs,
            reg=cfg.csp_regularization,
            log=cfg.log_power,
            cov_est=cfg.covariance_estimation,
            transform_into="average_power",
            norm_trace=cfg.norm_trace,
            component_order=cfg.component_order,
        )
        x_train = csp.fit_transform(band[train_positions], y[train_positions])
        x_eval = csp.transform(band[eval_positions])
        train_features.append(x_train)
        eval_features.append(x_eval)
    x_train_all = np.concatenate(train_features, axis=1).astype(np.float64)
    x_eval_all = np.concatenate(eval_features, axis=1).astype(np.float64)
    if not np.isfinite(x_train_all).all() or not np.isfinite(x_eval_all).all():
        raise ValueError("CSP produced non-finite features.")
    return x_train_all, x_eval_all


def _fit_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    c: float,
    cfg: FBCSPConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if len(np.unique(y_train)) != 2:
        raise ValueError("Every classifier training partition must contain both classes.")
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_eval_scaled = scaler.transform(x_eval)
    classifier = LogisticRegression(
        C=c,
        class_weight=cfg.class_weight,
        solver=cfg.solver,
        max_iter=cfg.max_iter,
        random_state=cfg.random_state,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=ConvergenceWarning)
        classifier.fit(x_train_scaled, y_train)
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError(f"Unexpected fitted classes: {classifier.classes_}.")
    scores = classifier.predict_proba(x_eval_scaled)[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError("The FBCSP classifier produced non-finite probabilities.")
    return classifier.predict(x_eval_scaled).astype(np.int64), scores


def _select_configuration(
    aggregates: dict[tuple[int, float], tuple[float, float]],
) -> tuple[int, float]:
    """Ties prefer fewer CSP pairs, then stronger logistic regularization."""
    best = max(mean for mean, _ in aggregates.values())
    return next(
        config
        for config, (mean, _) in sorted(aggregates.items())
        if np.isclose(mean, best, rtol=0, atol=1e-12)
    )


def nested_fbcsp_loso(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    cfg: FBCSPConfig | None = None,
    *,
    verbose: bool = False,
) -> FBCSPResult:
    """Run outer LOSO with three-fold subject-level FBCSP configuration selection."""
    cfg = cfg or FBCSPConfig()
    X, y, subject_ids = _validate_inputs(X, y, subject_ids, cfg)
    subjects = np.unique(subject_ids)
    bands = filter_bank(X, cfg)
    result = FBCSPResult()
    configurations = [(pairs, c) for pairs in sorted(cfg.csp_pairs) for c in sorted(cfg.c_grid)]

    for outer_subject in subjects:
        outer_test = subject_ids == outer_subject
        outer_train = ~outer_test
        assignments = make_inner_fold_assignments(
            subjects, int(outer_subject), cfg.inner_splits, cfg.split_seed
        )
        result.assignments[int(outer_subject)] = assignments
        per_config_scores = {config: [] for config in configurations}

        for inner_fold in range(cfg.inner_splits):
            validation_subjects = sorted(
                subject for subject, fold in assignments.items() if fold == inner_fold
            )
            inner_valid = outer_train & np.isin(subject_ids, validation_subjects)
            inner_train = outer_train & ~inner_valid
            if not inner_valid.any() or not inner_train.any():
                raise ValueError("Empty inner training or validation partition.")
            train_positions = np.flatnonzero(inner_train)
            valid_positions = np.flatnonzero(inner_valid)
            for pairs in sorted(cfg.csp_pairs):
                x_train, x_valid = _fit_csp_features(
                    bands, y, train_positions, valid_positions, pairs, cfg
                )
                for c in sorted(cfg.c_grid):
                    _, y_score = _fit_logistic(x_train, y[inner_train], x_valid, c, cfg)
                    validation_y = y[inner_valid]
                    validation_subject_ids = subject_ids[inner_valid]
                    for validation_subject in validation_subjects:
                        subject_mask = validation_subject_ids == validation_subject
                        score = float(
                            roc_auc_score(validation_y[subject_mask], y_score[subject_mask])
                        )
                        per_config_scores[(pairs, c)].append(score)
                        result.inner_scores.append(
                            {
                                "outer_subject": int(outer_subject),
                                "inner_fold": inner_fold,
                                "inner_subject": validation_subject,
                                "csp_pairs": pairs,
                                "C": c,
                                "selection_metric": "auc",
                                "score": score,
                                "n_train": int(inner_train.sum()),
                                "n_validation": int(subject_mask.sum()),
                            }
                        )
            if verbose:
                print(
                    f"FBCSP outer={int(outer_subject)} inner={inner_fold} complete",
                    flush=True,
                )

        aggregates = {
            config: (float(np.mean(scores)), float(np.std(scores, ddof=1)))
            for config, scores in per_config_scores.items()
        }
        selected_pairs, selected_c = _select_configuration(aggregates)
        selected_mean, selected_std = aggregates[(selected_pairs, selected_c)]
        train_positions = np.flatnonzero(outer_train)
        test_positions = np.flatnonzero(outer_test)
        x_train, x_test = _fit_csp_features(
            bands, y, train_positions, test_positions, selected_pairs, cfg
        )
        y_pred, y_score = _fit_logistic(x_train, y[outer_train], x_test, selected_c, cfg)
        y_test = y[outer_test]
        result.folds.append(
            {
                "test_subject": int(outer_subject),
                "selected_csp_pairs": selected_pairs,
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
        for sample_index, truth, prediction, score in zip(
            test_positions, y_test, y_pred, y_score, strict=True
        ):
            result.predictions.append(
                {
                    "sample_index": int(sample_index),
                    "test_subject": int(outer_subject),
                    "y_true": int(truth),
                    "y_pred": int(prediction),
                    "y_score": float(score),
                }
            )
        if verbose:
            print(
                f"FBCSP outer={int(outer_subject)} selected pairs={selected_pairs} "
                f"C={selected_c:g} AUC={result.folds[-1]['auc']:.6f}",
                flush=True,
            )

    return result

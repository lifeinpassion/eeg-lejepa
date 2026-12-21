"""Binary frozen-feature probing with the common Stage B1 inner fold plan."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from eeg_slm.eval.fbcsp import make_inner_fold_assignments
from eeg_slm.eval.nested_probe import (
    NestedProbeConfig,
    NestedProbeResult,
    _fit_binary_logistic,
    _selection_score,
    _validate_inputs,
)


@dataclass
class GroupedProbeResult(NestedProbeResult):
    """Nested-probe outputs plus deterministic inner-fold assignments."""

    assignments: dict[int, dict[int, int]] = field(default_factory=dict)


def nested_binary_probe_grouped_loso(
    features: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    cfg: NestedProbeConfig,
    *,
    inner_splits: int = 3,
    split_seed: int = 20261219,
) -> GroupedProbeResult:
    """Select C on common inner subject folds, then evaluate each outer subject."""
    features, y, subject_ids = _validate_inputs(features, y, subject_ids)
    subjects = np.unique(subject_ids)
    if len(subjects) < inner_splits + 1:
        raise ValueError("The cohort is too small for the requested outer/inner split.")
    for subject in subjects:
        if len(np.unique(y[subject_ids == subject])) != 2:
            raise ValueError(
                f"Subject {subject} does not contain both classes; refusing to omit the fold."
            )
    result = GroupedProbeResult()
    c_grid = tuple(sorted(cfg.c_grid))

    for outer_subject in subjects:
        outer_test = subject_ids == outer_subject
        outer_train = ~outer_test
        assignments = make_inner_fold_assignments(
            subjects, int(outer_subject), inner_splits, split_seed
        )
        result.assignments[int(outer_subject)] = assignments
        per_c_scores = {c: [] for c in c_grid}

        for inner_fold in range(inner_splits):
            validation_subjects = sorted(
                subject for subject, fold in assignments.items() if fold == inner_fold
            )
            inner_valid = outer_train & np.isin(subject_ids, validation_subjects)
            inner_train = outer_train & ~inner_valid
            if not inner_valid.any() or not inner_train.any():
                raise ValueError("Empty inner training or validation partition.")
            for c in c_grid:
                y_pred, y_score = _fit_binary_logistic(
                    features, y, inner_train, inner_valid, c, cfg
                )
                validation_y = y[inner_valid]
                validation_subject_ids = subject_ids[inner_valid]
                for validation_subject in validation_subjects:
                    subject_mask = validation_subject_ids == validation_subject
                    if cfg.selection_metric == "auc":
                        score = float(
                            roc_auc_score(validation_y[subject_mask], y_score[subject_mask])
                        )
                    else:
                        score = _selection_score(
                            validation_y[subject_mask],
                            y_pred[subject_mask],
                            y_score[subject_mask],
                            cfg.selection_metric,
                        )
                    per_c_scores[c].append(score)
                    result.inner_scores.append(
                        {
                            "outer_subject": int(outer_subject),
                            "inner_fold": inner_fold,
                            "inner_subject": validation_subject,
                            "C": c,
                            "selection_metric": cfg.selection_metric,
                            "score": score,
                            "n_train": int(inner_train.sum()),
                            "n_validation": int(subject_mask.sum()),
                        }
                    )

        aggregates = {
            c: (float(np.mean(scores)), float(np.std(scores, ddof=1)))
            for c, scores in per_c_scores.items()
        }
        best_score = max(mean for mean, _ in aggregates.values())
        selected_c = next(
            c
            for c, (mean, _) in aggregates.items()
            if np.isclose(mean, best_score, rtol=0, atol=1e-12)
        )
        selected_mean, selected_std = aggregates[selected_c]
        y_pred, y_score = _fit_binary_logistic(
            features, y, outer_train, outer_test, selected_c, cfg
        )
        test_positions = np.flatnonzero(outer_test)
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

    return result

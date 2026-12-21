"""Regression tests for the frozen revision FBCSP baseline."""

from __future__ import annotations

import numpy as np

from eeg_slm.eval import fbcsp as fbcsp_module
from eeg_slm.eval.fbcsp import (
    FBCSPConfig,
    _select_configuration,
    filter_bank,
    make_inner_fold_assignments,
    nested_fbcsp_loso,
)


def _synthetic_epochs(
    n_subjects: int = 5, n_per_subject: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(91)
    subject_ids = np.repeat(np.arange(n_subjects), n_per_subject).astype(np.int64)
    y = np.tile(np.array([0, 1] * (n_per_subject // 2), dtype=np.int64), n_subjects)
    times = np.arange(100) / 100.0
    X = 0.1 * rng.normal(size=(len(y), 4, len(times)))
    signal = np.sin(2 * np.pi * 6 * times)
    X[y == 0, 0, :] += signal
    X[y == 1, 1, :] += signal
    return X.astype(np.float32), y, subject_ids


def _test_config() -> FBCSPConfig:
    return FBCSPConfig(
        sfreq=100.0,
        bands_hz=((4.0, 8.0), (8.0, 12.0)),
        csp_pairs=(1,),
        c_grid=(0.01, 1.0),
        inner_splits=3,
        max_iter=500,
    )


def test_nested_fbcsp_outputs_complete_traces_and_training_only_csp(monkeypatch) -> None:
    X, y, subjects = _synthetic_epochs()
    fit_sizes = []
    original_csp = fbcsp_module.CSP

    class SpyCSP(original_csp):
        def fit(self, X, y):
            fit_sizes.append(len(y))
            return super().fit(X, y)

    monkeypatch.setattr(fbcsp_module, "CSP", SpyCSP)
    result = nested_fbcsp_loso(X, y, subjects, _test_config())
    assert len(result.folds) == 5
    assert len(result.predictions) == len(y)
    assert len(result.inner_scores) == 5 * 4 * 2
    assert result.summary()["n_folds"] == 5
    assert all(0 <= row["auc"] <= 1 for row in result.folds)
    assert set(fit_sizes) == {20, 30, 40}
    for outer, assignments in result.assignments.items():
        assert outer not in assignments
        assert set(assignments.values()) == {0, 1, 2}
        assert len(assignments) == 4
        rows = [row for row in result.inner_scores if row["outer_subject"] == outer]
        assert len(rows) == 8
        assert {row["inner_fold"] for row in rows} == {0, 1, 2}
        for c in (0.01, 1.0):
            config_rows = [row for row in rows if row["C"] == c]
            assert {row["inner_subject"] for row in config_rows} == set(assignments)
            assert all(row["n_validation"] == 10 for row in config_rows)


def test_outer_test_epochs_cannot_affect_inner_selection() -> None:
    X, y, subjects = _synthetic_epochs()
    cfg = _test_config()
    baseline = nested_fbcsp_loso(X, y, subjects, cfg)
    changed = X.copy()
    changed[subjects == 3] += 1_000.0
    perturbed = nested_fbcsp_loso(changed, y, subjects, cfg)
    base_fold = next(row for row in baseline.folds if row["test_subject"] == 3)
    new_fold = next(row for row in perturbed.folds if row["test_subject"] == 3)
    assert base_fold["selected_csp_pairs"] == new_fold["selected_csp_pairs"]
    assert base_fold["selected_C"] == new_fold["selected_C"]
    base_inner = [row for row in baseline.inner_scores if row["outer_subject"] == 3]
    new_inner = [row for row in perturbed.inner_scores if row["outer_subject"] == 3]
    assert base_inner == new_inner


def test_filter_bank_processes_epochs_independently() -> None:
    X, _, _ = _synthetic_epochs(n_subjects=4, n_per_subject=4)
    cfg = _test_config()
    baseline = filter_bank(X, cfg)
    changed = X.copy()
    changed[1:] += 10_000.0
    perturbed = filter_bank(changed, cfg)
    for base_band, new_band in zip(baseline, perturbed, strict=True):
        np.testing.assert_array_equal(base_band[0], new_band[0])


def test_fbcsp_ties_prefer_fewer_components_then_smaller_c() -> None:
    aggregates = {
        (2, 0.01): (0.8, 0.1),
        (1, 100.0): (0.8, 0.2),
        (1, 0.1): (0.8, 0.3),
        (1, 1.0): (0.7, 0.1),
    }
    assert _select_configuration(aggregates) == (1, 0.1)


def test_inner_assignments_are_deterministic_and_exclude_outer_subject() -> None:
    subjects = np.arange(1, 21)
    first = make_inner_fold_assignments(subjects, 1, 3, 20261219)
    second = make_inner_fold_assignments(subjects, 1, 3, 20261219)
    assert first == second
    assert 1 not in first
    assert set(first) == set(range(2, 21))
    assert set(first.values()) == {0, 1, 2}

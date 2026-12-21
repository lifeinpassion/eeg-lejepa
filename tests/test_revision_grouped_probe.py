"""Tests for the common three-fold subject-level Stage B1 probe."""

from __future__ import annotations

import numpy as np

from eeg_slm.eval.fbcsp import make_inner_fold_assignments
from eeg_slm.eval.grouped_probe import nested_binary_probe_grouped_loso
from eeg_slm.eval.nested_probe import NestedProbeConfig


def _features() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(17)
    subjects = np.repeat(np.arange(5), 12).astype(np.int64)
    y = np.tile(np.array([0, 1] * 6, dtype=np.int64), 5)
    features = rng.normal(size=(len(y), 4))
    features[:, 0] += 3 * y
    return features, y, subjects


def test_grouped_probe_complete_traces_and_shared_assignments() -> None:
    features, y, subjects = _features()
    cfg = NestedProbeConfig(c_grid=(0.01, 1.0, 100.0))
    result = nested_binary_probe_grouped_loso(features, y, subjects, cfg)
    assert len(result.folds) == 5
    assert len(result.predictions) == len(y)
    assert len(result.inner_scores) == 5 * 4 * 3
    assert result.mean_auc > 0.9
    for outer, assignments in result.assignments.items():
        expected = make_inner_fold_assignments(subjects, outer, 3, 20261219)
        assert assignments == expected
        rows = [row for row in result.inner_scores if row["outer_subject"] == outer]
        assert len(rows) == 12
        assert {row["inner_fold"] for row in rows} == {0, 1, 2}
        for c in (0.01, 1.0, 100.0):
            config_rows = [row for row in rows if row["C"] == c]
            assert {row["inner_subject"] for row in config_rows} == set(assignments)
            assert all(row["n_validation"] == 12 for row in config_rows)


def test_grouped_probe_outer_test_cannot_affect_selection() -> None:
    features, y, subjects = _features()
    cfg = NestedProbeConfig(c_grid=(0.01, 1.0, 100.0))
    baseline = nested_binary_probe_grouped_loso(features, y, subjects, cfg)
    changed = features.copy()
    changed[subjects == 3] += 1_000.0
    perturbed = nested_binary_probe_grouped_loso(changed, y, subjects, cfg)
    base_fold = next(row for row in baseline.folds if row["test_subject"] == 3)
    new_fold = next(row for row in perturbed.folds if row["test_subject"] == 3)
    assert base_fold["selected_C"] == new_fold["selected_C"]
    base_inner = [row for row in baseline.inner_scores if row["outer_subject"] == 3]
    new_inner = [row for row in perturbed.inner_scores if row["outer_subject"] == 3]
    assert base_inner == new_inner


def test_grouped_probe_ties_prefer_smallest_c() -> None:
    _, y, subjects = _features()
    features = np.zeros((len(y), 3))
    cfg = NestedProbeConfig(c_grid=(100.0, 0.01, 1.0))
    result = nested_binary_probe_grouped_loso(features, y, subjects, cfg)
    assert {row["selected_C"] for row in result.folds} == {0.01}

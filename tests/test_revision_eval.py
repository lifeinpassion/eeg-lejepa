"""Regression tests for the repaired revision evaluation protocol."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
import torch
from torch import nn

from eeg_slm.data.preprocessing import zscore_per_channel
from eeg_slm.eval import nested_probe as nested_module
from eeg_slm.eval.motor_imagery import _subsample_rest_for_balance
from eeg_slm.eval.nested_probe import NestedProbeConfig, nested_binary_probe_loso
from eeg_slm.eval.paired import exact_sign_flip_mean_pvalue, holm_adjust
from eeg_slm.models import (
    EEGLeJEPA,
    EEGLeJEPAConfig,
    build_matched_random_control,
    load_eeg_lejepa_checkpoint,
)
from eeg_slm.training.supervised import (
    NonFiniteTrainingError,
    SupervisedTrainConfig,
    _eval_classifier,
    _train_one_fold,
    supervised_loso,
)


def _synthetic_features(
    n_subjects: int = 4, n_per_subject: int = 12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    subject_ids = np.repeat(np.arange(n_subjects), n_per_subject).astype(np.int64)
    y = np.tile(np.array([0, 1] * (n_per_subject // 2), dtype=np.int64), n_subjects)
    features = rng.normal(size=(len(y), 5))
    features[:, 0] += 4.0 * y
    features[:, 1] += 0.25 * subject_ids
    return features, y, subject_ids


def test_nested_probe_outputs_every_fold_and_prediction() -> None:
    features, y, subjects = _synthetic_features()
    cfg = NestedProbeConfig(c_grid=(0.01, 1.0, 100.0))
    result = nested_binary_probe_loso(features, y, subjects, cfg)
    assert len(result.folds) == 4
    assert len(result.predictions) == len(y)
    # Four outer folds x three inner subjects x three C values.
    assert len(result.inner_scores) == 36
    assert result.mean_accuracy > 0.9
    assert result.mean_auc > 0.9
    for row in result.folds:
        assert row["selected_C"] in cfg.c_grid
        assert row["n_train"] == 36
        assert row["n_test"] == 12
    summary = result.summary()
    for metric in ("accuracy", "balanced_accuracy", "auc"):
        values = np.array([row[metric] for row in result.folds])
        assert summary[f"mean_{metric}"] == pytest.approx(values.mean())
        assert summary[f"std_{metric}"] == pytest.approx(values.std(ddof=1))


def test_exact_sign_flip_and_holm_reference_values() -> None:
    # All eight sign assignments for [1, 2, 3]: only all-positive and
    # all-negative match the observed absolute sum of six.
    assert exact_sign_flip_mean_pvalue(np.array([1.0, 2.0, 3.0])) == 0.25
    assert exact_sign_flip_mean_pvalue(np.zeros(4)) == 1.0
    np.testing.assert_allclose(holm_adjust(np.array([0.04, 0.01])), [0.04, 0.02])


def test_scaler_is_fit_only_on_current_training_partition(monkeypatch) -> None:
    features, y, subjects = _synthetic_features()
    fit_sizes: list[int] = []
    original_scaler = nested_module.StandardScaler

    class SpyScaler(original_scaler):
        def fit(self, X, y=None, sample_weight=None):
            fit_sizes.append(len(X))
            return super().fit(X, y, sample_weight=sample_weight)

    monkeypatch.setattr(nested_module, "StandardScaler", SpyScaler)
    nested_binary_probe_loso(
        features, y, subjects, NestedProbeConfig(c_grid=(0.01, 1.0, 100.0))
    )
    assert len(fit_sizes) == 40
    for outer_start in range(0, 40, 10):
        # Nine inner fits (3 validation subjects x 3 C values), then outer refit.
        assert fit_sizes[outer_start : outer_start + 9] == [24] * 9
        assert fit_sizes[outer_start + 9] == 36


def test_outer_test_features_cannot_affect_inner_selection() -> None:
    features, y, subjects = _synthetic_features()
    cfg = NestedProbeConfig(c_grid=(0.01, 1.0, 100.0))
    baseline = nested_binary_probe_loso(features, y, subjects, cfg)
    changed = features.copy()
    changed[subjects == 3] += 1_000_000.0
    perturbed = nested_binary_probe_loso(changed, y, subjects, cfg)

    base_fold = next(row for row in baseline.folds if row["test_subject"] == 3)
    new_fold = next(row for row in perturbed.folds if row["test_subject"] == 3)
    assert base_fold["selected_C"] == new_fold["selected_C"]
    base_inner = [row for row in baseline.inner_scores if row["outer_subject"] == 3]
    new_inner = [row for row in perturbed.inner_scores if row["outer_subject"] == 3]
    assert base_inner == new_inner


def test_exact_selection_ties_prefer_strongest_regularization() -> None:
    _, y, subjects = _synthetic_features()
    features = np.zeros((len(y), 5), dtype=np.float64)
    result = nested_binary_probe_loso(
        features, y, subjects, NestedProbeConfig(c_grid=(100.0, 0.01, 1.0))
    )
    assert {row["selected_C"] for row in result.folds} == {0.01}


def test_invalid_outer_fold_raises_instead_of_being_skipped() -> None:
    features, y, subjects = _synthetic_features()
    y = y.copy()
    y[subjects == 2] = 0
    with pytest.raises(ValueError, match="refusing to omit the fold"):
        nested_binary_probe_loso(features, y, subjects)


def test_nonfinite_features_raise() -> None:
    features, y, subjects = _synthetic_features()
    features[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        nested_binary_probe_loso(features, y, subjects)


def test_epoch_zscore_uses_no_cross_epoch_information() -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(size=(3, 2, 100)).astype(np.float32)
    baseline = zscore_per_channel(X)
    changed = X.copy()
    changed[1:] = 1_000_000.0
    perturbed = zscore_per_channel(changed)
    np.testing.assert_allclose(baseline[0], perturbed[0], rtol=0, atol=0)
    np.testing.assert_allclose(baseline[0].mean(axis=-1), 0.0, atol=1e-6)
    np.testing.assert_allclose(baseline[0].std(axis=-1), 1.0, atol=1e-5)


def test_rest_balance_seed_controls_a_reproducible_shared_stream() -> None:
    X = np.arange(36, dtype=np.float32).reshape(18, 2)
    y = np.array([0] * 12 + [1] * 6, dtype=np.int64)

    def select_two_subjects(seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        first_x, first_y = _subsample_rest_for_balance(X, y, rng)
        second_x, second_y = _subsample_rest_for_balance(X, y, rng)
        for selected_y in (first_y, second_y):
            assert np.count_nonzero(selected_y == 0) == 6
            assert np.count_nonzero(selected_y == 1) == 6
        return first_x[:, 0], second_x[:, 0]

    first = select_two_subjects(42)
    repeated = select_two_subjects(42)
    different = select_two_subjects(43)
    for actual, expected in zip(first, repeated, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(np.concatenate(first), np.concatenate(different))
    np.testing.assert_array_equal(first[0][-6:], X[y == 1, 0])


def test_large_checkpoint_loads_strictly_and_recovers_architecture(tmp_path) -> None:
    cfg = EEGLeJEPAConfig.large()
    cfg.encoder.n_channels = 22
    cfg.encoder.patch_size = 40
    model = EEGLeJEPA(cfg)
    path = tmp_path / "large.pt"
    torch.save(model.state_dict(), path)
    loaded = load_eeg_lejepa_checkpoint(path, expected_channels=22)
    assert loaded.cfg.encoder.embed_dim == 256
    assert loaded.cfg.encoder.mlp_depth == 3
    assert loaded.cfg.predictor.depth == 6
    assert loaded.cfg.encoder.n_channels == 22
    assert loaded.num_parameters == model.num_parameters
    with pytest.raises(ValueError, match="expects 22 input channels"):
        load_eeg_lejepa_checkpoint(path, expected_channels=64)


def test_random_controls_match_architecture_and_seed() -> None:
    reference = EEGLeJEPA(EEGLeJEPAConfig.large())
    control_a = build_matched_random_control(reference, seed=123)
    control_b = build_matched_random_control(reference, seed=123)
    control_c = build_matched_random_control(reference, seed=124)
    assert asdict(control_a.cfg) == asdict(reference.cfg)
    assert control_a.num_parameters == reference.num_parameters
    assert set(control_a.state_dict()) == set(reference.state_dict())
    for key, tensor in reference.state_dict().items():
        assert control_a.state_dict()[key].shape == tensor.shape
    assert torch.equal(
        control_a.encoder.patch_embed.weight, control_b.encoder.patch_embed.weight
    )
    assert not torch.equal(
        control_a.encoder.patch_embed.weight, control_c.encoder.patch_embed.weight
    )


class _NonFiniteModel(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.tensor(1.0))
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.full(
            (x.shape[0], 2), self.value, dtype=x.dtype, device=x.device
        )
        return logits + self.dummy


def test_supervised_nonfinite_loss_aborts_fold() -> None:
    model = _NonFiniteModel(float("nan"))
    cfg = SupervisedTrainConfig(n_steps=1, batch_size=2, warmup_steps=1)
    with pytest.raises(NonFiniteTrainingError, match="Non-finite loss"):
        _train_one_fold(
            model,
            np.ones((4, 1), dtype=np.float32),
            np.array([0, 1, 0, 1]),
            cfg,
            device="cpu",
        )


def test_supervised_nonfinite_logits_are_not_sanitized() -> None:
    model = _NonFiniteModel(float("inf"))
    with pytest.raises(NonFiniteTrainingError, match="Non-finite logits"):
        _eval_classifier(
            model,
            np.ones((2, 1), dtype=np.float32),
            np.array([0, 1]),
            device="cpu",
            batch_size=2,
        )


def test_supervised_invalid_fold_is_not_silently_skipped() -> None:
    X = np.ones((12, 1), dtype=np.float32)
    y = np.tile(np.array([0, 1, 0, 1]), 3)
    subjects = np.repeat(np.arange(3), 4)
    y[subjects == 0] = 0
    cfg = SupervisedTrainConfig(n_steps=1, batch_size=2, warmup_steps=1)
    with pytest.raises(ValueError, match="refusing to skip the fold"):
        supervised_loso(
            lambda: _NonFiniteModel(float("nan")),
            X,
            y,
            subjects,
            cfg,
            device="cpu",
            verbose_each_fold=False,
        )


def test_supervised_loso_reports_failed_subject() -> None:
    X = np.ones((12, 1), dtype=np.float32)
    y = np.tile(np.array([0, 1, 0, 1]), 3)
    subjects = np.repeat(np.arange(3), 4)
    cfg = SupervisedTrainConfig(n_steps=1, batch_size=2, warmup_steps=1)
    with pytest.raises(NonFiniteTrainingError, match="subject 0"):
        supervised_loso(
            lambda: _NonFiniteModel(float("nan")),
            X,
            y,
            subjects,
            cfg,
            device="cpu",
            verbose_each_fold=False,
        )

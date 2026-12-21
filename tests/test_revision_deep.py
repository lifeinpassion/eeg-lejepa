"""Regression tests for the frozen Stage B2 deep-baseline evaluation."""

from __future__ import annotations

import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from torch import nn

from eeg_slm.eval.nested_deep import (
    DeepEvalResult,
    DeepTrainConfig,
    load_deep_checkpoint,
    nested_deep_loso,
    save_deep_checkpoint,
    train_deep_model,
)
from eeg_slm.models import (
    EEGClassifier,
    EEGClassifierConfig,
    EEGNet,
    EEGNetConfig,
    ShallowConvNet,
    ShallowConvNetConfig,
    load_eeg_lejepa_checkpoint,
)
from eeg_slm.training.supervised import NonFiniteTrainingError
from eeg_slm.utils.seeding import set_global_seed


class TinyClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 3, kernel_size=3)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.conv(x).mean(dim=-1)))


class NonFiniteClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((len(x), 2), device=x.device) * self.weight
        return logits * torch.nan


def _tiny_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    subject_ids = np.repeat(np.arange(1, 6), 4)
    y = np.tile([0, 0, 1, 1], 5).astype(np.int64)
    X = rng.normal(size=(20, 4, 16)).astype(np.float32)
    X += (2 * y - 1)[:, None, None] * 0.2
    return X, y, subject_ids


def _tiny_cfg() -> DeepTrainConfig:
    return DeepTrainConfig(
        max_steps=2,
        batch_size=4,
        eval_batch_size=4,
        learning_rates=(0.001, 0.01),
        warmup_steps=1,
        inner_splits=2,
        split_seed=20261219,
        inner_seed=3001,
        final_seeds=(3001, 3002),
    )


@pytest.mark.parametrize(
    ("model", "expected_head"),
    [
        (EEGNet(EEGNetConfig()), 400),
        (ShallowConvNet(ShallowConvNetConfig()), 2440),
    ],
)
def test_deep_architectures_forward_backward_and_constraints(model, expected_head: int) -> None:
    assert model.head.in_features == expected_head
    model.train()
    x = torch.randn(3, 64, 800)
    logits = model(x)
    assert logits.shape == (3, 2) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert model.temporal.weight.norm(p=2, dim=(1, 2, 3)).max() <= model.cfg.max_norm + 1e-5
    assert model.spatial.weight.norm(p=2, dim=(1, 2, 3)).max() <= model.cfg.max_norm + 1e-5
    temporal_before = model.temporal.weight.detach().clone()
    spatial_before = model.spatial.weight.detach().clone()
    model.temporal.enforce_constraint()
    model.spatial.enforce_constraint()
    assert torch.equal(model.temporal.weight, temporal_before)
    assert torch.equal(model.spatial.weight, spatial_before)


def _reference_eegnet_forward(model: EEGNet, x: torch.Tensor) -> torch.Tensor:
    x = x.unsqueeze(1)
    x = model.temporal_bn(model.temporal(x))
    x = model.spatial_bn(model.spatial(x))
    x = model.dropout(model.pool_1(F.elu(x)))
    x = model.separable_pointwise(model.separable_depthwise(x))
    x = model.separable_bn(x)
    x = model.dropout(model.pool_2(F.elu(x)))
    return model.head(x.flatten(start_dim=1))


def _reference_shallow_forward(model: ShallowConvNet, x: torch.Tensor) -> torch.Tensor:
    x = x.unsqueeze(1)
    x = model.bn(model.spatial(model.temporal(x)))
    x = model.pool(x.square())
    x = torch.log(x.clamp(min=model.cfg.log_epsilon))
    x = model.dropout(x)
    return model.head(x.flatten(start_dim=1))


@pytest.mark.parametrize(
    ("model", "reference"),
    [
        (EEGNet(EEGNetConfig()), _reference_eegnet_forward),
        (ShallowConvNet(ShallowConvNetConfig()), _reference_shallow_forward),
    ],
)
def test_optimized_convolutions_match_original_2d_formula(model, reference) -> None:
    model.eval()
    x = torch.randn(2, 64, 800)
    with torch.no_grad():
        actual = model(x)
        expected = reference(model, x)
    assert torch.allclose(actual, expected, rtol=1e-4, atol=1e-4), (
        (actual - expected).abs().max().item()
    )


def test_nested_deep_complete_traces_and_selection() -> None:
    X, y, subjects = _tiny_data()
    result = nested_deep_loso(TinyClassifier, X, y, subjects, _tiny_cfg(), device="cpu")
    assert len(result.folds) == 10
    assert len(result.inner_scores) == 40
    assert len(result.inner_runs) == 20
    assert len(result.predictions) == 40
    assert len(result.assignments) == 5

    grouped = defaultdict(list)
    for row in result.inner_scores:
        grouped[(row["outer_subject"], row["learning_rate"])].append(row["score"])
    for outer in range(1, 6):
        curves = {rate: np.mean(scores) for (subject, rate), scores in grouped.items() if subject == outer}
        best = max(curves.values())
        selected = min(rate for rate, score in curves.items() if np.isclose(score, best, atol=1e-12))
        folds = [row for row in result.folds if row["test_subject"] == outer]
        assert len(folds) == 2
        assert {row["final_seed"] for row in folds} == {3001, 3002}
        assert all(row["selected_learning_rate"] == selected for row in folds)
        assert all(row["n_train"] == 16 and row["n_test"] == 4 for row in folds)

    for fold in result.folds:
        predictions = [
            row
            for row in result.predictions
            if row["test_subject"] == fold["test_subject"]
            and row["final_seed"] == fold["final_seed"]
        ]
        truth = np.asarray([row["y_true"] for row in predictions])
        pred = np.asarray([row["y_pred"] for row in predictions])
        score = np.asarray([row["y_score"] for row in predictions])
        assert fold["accuracy"] == pytest.approx(accuracy_score(truth, pred))
        assert fold["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(truth, pred))
        assert fold["auc"] == pytest.approx(roc_auc_score(truth, score))


def test_outer_test_cannot_affect_its_inner_selection() -> None:
    X, y, subjects = _tiny_data()
    original = nested_deep_loso(TinyClassifier, X, y, subjects, _tiny_cfg(), device="cpu")
    changed = X.copy()
    changed[subjects == 3] = 1000.0
    perturbed = nested_deep_loso(TinyClassifier, changed, y, subjects, _tiny_cfg(), device="cpu")
    original_inner = [row for row in original.inner_scores if row["outer_subject"] == 3]
    perturbed_inner = [row for row in perturbed.inner_scores if row["outer_subject"] == 3]
    assert original_inner == perturbed_inner
    original_fold = next(row for row in original.folds if row["test_subject"] == 3)
    perturbed_fold = next(row for row in perturbed.folds if row["test_subject"] == 3)
    assert original_fold["selected_learning_rate"] == perturbed_fold["selected_learning_rate"]


def test_nested_deep_is_deterministic_on_cpu() -> None:
    X, y, subjects = _tiny_data()
    first = nested_deep_loso(TinyClassifier, X, y, subjects, _tiny_cfg(), device="cpu")
    second = nested_deep_loso(TinyClassifier, X, y, subjects, _tiny_cfg(), device="cpu")
    assert first.folds == second.folds
    assert first.inner_scores == second.inner_scores
    assert first.predictions == second.predictions


def _assert_deep_results_equal(actual: DeepEvalResult, expected: DeepEvalResult) -> None:
    assert actual.folds == expected.folds
    assert actual.inner_scores == expected.inner_scores
    assert actual.inner_runs == expected.inner_runs
    assert actual.inner_history == expected.inner_history
    assert actual.predictions == expected.predictions
    assert actual.assignments == expected.assignments


def test_interrupted_checkpoint_resume_exactly_matches_uninterrupted(tmp_path) -> None:
    X, y, subjects = _tiny_data()
    expected = nested_deep_loso(TinyClassifier, X, y, subjects, _tiny_cfg(), device="cpu")
    root = tmp_path / "checkpoints" / "tiny" / "left_right"

    class SimulatedInterruption(Exception):
        pass

    def interrupt_after_first_outer(result: DeepEvalResult) -> None:
        progress = save_deep_checkpoint(root, "left_right", "tiny", result)
        if len(progress["completed_outer_subjects"]) == 1:
            raise SimulatedInterruption

    with pytest.raises(SimulatedInterruption):
        nested_deep_loso(
            TinyClassifier,
            X,
            y,
            subjects,
            _tiny_cfg(),
            device="cpu",
            checkpoint_callback=interrupt_after_first_outer,
        )

    loaded = load_deep_checkpoint(root, "left_right", "tiny")
    assert loaded is not None
    initial, progress = loaded
    assert progress["completed_outer_subjects"] == [1]
    actual = nested_deep_loso(
        TinyClassifier,
        X,
        y,
        subjects,
        _tiny_cfg(),
        device="cpu",
        initial_result=initial,
        checkpoint_callback=lambda result: save_deep_checkpoint(
            root, "left_right", "tiny", result
        ),
    )
    _assert_deep_results_equal(actual, expected)
    final_progress = load_deep_checkpoint(root, "left_right", "tiny")[1]
    assert final_progress["completed_outer_subjects"] == [1, 2, 3, 4, 5]
    assert len(list((root / "generations").iterdir())) == 5


def test_resume_rejects_partial_outer_seed_or_changed_labels() -> None:
    X, y, subjects = _tiny_data()
    complete = nested_deep_loso(TinyClassifier, X, y, subjects, _tiny_cfg(), device="cpu")
    missing_seed = DeepEvalResult(
        folds=complete.folds[:-1],
        inner_scores=complete.inner_scores,
        inner_runs=complete.inner_runs,
        predictions=complete.predictions,
        assignments=complete.assignments,
    )
    with pytest.raises(ValueError, match="final seeds"):
        nested_deep_loso(
            TinyClassifier, X, y, subjects, _tiny_cfg(), initial_result=missing_seed
        )

    changed_y = y.copy()
    changed_y[0] = 1 - changed_y[0]
    with pytest.raises(ValueError, match="labels"):
        nested_deep_loso(
            TinyClassifier, X, changed_y, subjects, _tiny_cfg(), initial_result=complete
        )


def test_checkpoint_identity_and_counts_fail_loudly(tmp_path) -> None:
    X, y, subjects = _tiny_data()
    root = tmp_path / "checkpoint"
    saved = []

    def save_first(result: DeepEvalResult) -> None:
        if not saved:
            save_deep_checkpoint(root, "left_right", "tiny", result)
            saved.append(True)

    nested_deep_loso(
        TinyClassifier,
        X,
        y,
        subjects,
        _tiny_cfg(),
        checkpoint_callback=save_first,
    )
    with pytest.raises(ValueError, match="identity"):
        load_deep_checkpoint(root, "rest_vs_activity", "tiny")
    with pytest.raises(ValueError, match="identity"):
        load_deep_checkpoint(root, "left_right", "other")


def test_nonfinite_deep_training_fails_loudly() -> None:
    X = np.zeros((8, 4, 16), dtype=np.float32)
    y = np.asarray([0, 1] * 4)
    with pytest.raises(NonFiniteTrainingError, match="logits"):
        train_deep_model(NonFiniteClassifier(), X, y, 0.001, _tiny_cfg(), "cpu", 3001)


def _deep_runner_module():
    path = Path(__file__).resolve().parents[1] / "scripts/20_revision_deep_baselines.py"
    spec = importlib.util.spec_from_file_location("revision_deep_runner", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pretrained_factory_fixture():
    root = Path(__file__).resolve().parents[1]
    raw_cfg = yaml.safe_load((root / "configs/revision_deep.yaml").read_text())
    reference = load_eeg_lejepa_checkpoint(
        root / "runs/clean-s51-100-10k/model_final.pt", expected_channels=64
    )
    return _deep_runner_module(), raw_cfg, reference


def test_pretrained_factory_loads_exact_encoder_and_preserves_seed_matched_head() -> None:
    runner, raw_cfg, reference = _pretrained_factory_fixture()
    kwargs = {
        "architecture": "supervised_jepa",
        "raw_cfg": raw_cfg,
        "n_channels": 64,
        "n_times": 800,
        "reference_encoder": reference.cfg.encoder,
    }

    set_global_seed(3001)
    expected_random = EEGClassifier(EEGClassifierConfig(encoder=reference.cfg.encoder))
    set_global_seed(3001)
    random_model = runner._model_factory(**kwargs)()
    random_rng_state = torch.random.get_rng_state()
    assert all(
        torch.equal(value, expected_random.state_dict()[key])
        for key, value in random_model.state_dict().items()
    )

    set_global_seed(3001)
    pretrained_model = runner._model_factory(
        **kwargs, pretrained_encoder_state=reference.encoder.state_dict()
    )()
    pretrained_rng_state = torch.random.get_rng_state()
    assert torch.equal(random_rng_state, pretrained_rng_state)
    assert torch.equal(pretrained_model.head.weight, random_model.head.weight)
    assert torch.equal(pretrained_model.head.bias, random_model.head.bias)
    assert all(
        torch.equal(value, reference.encoder.state_dict()[key])
        for key, value in pretrained_model.encoder.state_dict().items()
    )
    assert all(parameter.requires_grad for parameter in pretrained_model.parameters())
    assert not hasattr(pretrained_model, "predictor")


def test_pretrained_factory_rejects_incomplete_state_and_other_architectures() -> None:
    runner, raw_cfg, reference = _pretrained_factory_fixture()
    state = reference.encoder.state_dict()
    missing = {key: value for key, value in state.items() if key != "patch_embed.weight"}
    with pytest.raises(ValueError, match="state keys"):
        runner._model_factory(
            "supervised_jepa",
            raw_cfg,
            64,
            800,
            reference_encoder=reference.cfg.encoder,
            pretrained_encoder_state=missing,
        )()
    with pytest.raises(ValueError, match="only for supervised JEPA"):
        runner._model_factory(
            "eegnet", raw_cfg, 64, 800, pretrained_encoder_state=state
        )


def _tiny_early_cfg() -> DeepTrainConfig:
    return DeepTrainConfig(
        max_steps=4,
        batch_size=4,
        eval_batch_size=4,
        learning_rates=(0.001, 0.01),
        warmup_steps=1,
        inner_splits=2,
        split_seed=20261219,
        inner_seed=3001,
        final_seeds=(3001, 3002),
        early_stopping=True,
        eval_every=1,
        patience=1,
        min_steps=2,
    )


def test_early_stopping_history_selection_and_final_budget() -> None:
    X, y, subjects = _tiny_data()
    cfg = _tiny_early_cfg()
    result = nested_deep_loso(TinyClassifier, X, y, subjects, cfg, device="cpu")
    assert result.inner_history
    for outer in range(1, 6):
        runs = [row for row in result.inner_runs if row["outer_subject"] == outer]
        assert len(runs) == 4
        per_rate_scores = defaultdict(list)
        per_rate_best_steps = defaultdict(list)
        for run in runs:
            rate = run["learning_rate"]
            history = [
                row
                for row in result.inner_history
                if row["outer_subject"] == outer
                and row["inner_fold"] == run["inner_fold"]
                and row["learning_rate"] == rate
            ]
            steps = sorted({row["step"] for row in history})
            assert steps == list(range(1, run["stopped_step"] + 1))
            best_step = run["best_step"]
            best = [row for row in history if row["step"] == best_step]
            assert np.mean([row["score"] for row in best]) == pytest.approx(
                run["best_inner_auc_mean"]
            )
            scores = [
                row
                for row in result.inner_scores
                if row["outer_subject"] == outer
                and row["inner_fold"] == run["inner_fold"]
                and row["learning_rate"] == rate
            ]
            assert {row["score"] for row in scores} == {row["score"] for row in best}
            per_rate_scores[rate].extend(row["score"] for row in scores)
            per_rate_best_steps[rate].append(best_step)
        means = {rate: np.mean(scores) for rate, scores in per_rate_scores.items()}
        selected_rate = min(
            rate for rate, score in means.items() if np.isclose(score, max(means.values()), atol=1e-12)
        )
        folds = [row for row in result.folds if row["test_subject"] == outer]
        assert all(row["selected_learning_rate"] == selected_rate for row in folds)
        assert all(
            row["selected_steps"] == int(np.median(per_rate_best_steps[selected_rate]))
            for row in folds
        )


def test_early_stopping_interrupted_resume_is_exact(tmp_path) -> None:
    X, y, subjects = _tiny_data()
    cfg = _tiny_early_cfg()
    expected = nested_deep_loso(TinyClassifier, X, y, subjects, cfg, device="cpu")
    root = tmp_path / "checkpoint"
    saved = False

    def interrupt(result: DeepEvalResult) -> None:
        nonlocal saved
        if not saved:
            save_deep_checkpoint(root, "left_right", "tiny", result)
            saved = True
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        nested_deep_loso(
            TinyClassifier,
            X,
            y,
            subjects,
            cfg,
            device="cpu",
            checkpoint_callback=interrupt,
        )
    initial, _ = load_deep_checkpoint(root, "left_right", "tiny")
    resumed = nested_deep_loso(
        TinyClassifier,
        X,
        y,
        subjects,
        cfg,
        device="cpu",
        initial_result=initial,
    )
    _assert_deep_results_equal(resumed, expected)


def test_early_stopping_rejects_tampered_history() -> None:
    X, y, subjects = _tiny_data()
    cfg = _tiny_early_cfg()
    complete = nested_deep_loso(TinyClassifier, X, y, subjects, cfg, device="cpu")
    complete.inner_history[0]["score"] += 0.1
    with pytest.raises(ValueError, match="mean AUC|best checkpoint|inner scores"):
        nested_deep_loso(
            TinyClassifier,
            X,
            y,
            subjects,
            cfg,
            device="cpu",
            initial_result=complete,
        )

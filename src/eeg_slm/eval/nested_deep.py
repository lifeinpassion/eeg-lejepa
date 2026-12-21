"""Nested subject-level evaluation for end-to-end supervised deep baselines."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from torch import nn

from eeg_slm.eval.fbcsp import make_inner_fold_assignments
from eeg_slm.training.supervised import NonFiniteTrainingError
from eeg_slm.utils.seeding import set_global_seed


@dataclass(frozen=True)
class DeepTrainConfig:
    max_steps: int = 300
    batch_size: int = 64
    eval_batch_size: int = 128
    learning_rates: tuple[float, ...] = (1e-4, 5e-4, 1e-3)
    weight_decay: float = 0.01
    adam_betas: tuple[float, float] = (0.9, 0.999)
    warmup_steps: int = 30
    grad_clip: float = 1.0
    inner_splits: int = 3
    split_seed: int = 20261219
    inner_seed: int = 3001
    final_seeds: tuple[int, ...] = (3001, 3002, 3003)
    early_stopping: bool = False
    eval_every: int = 10
    patience: int = 5
    min_steps: int = 50

    def __post_init__(self) -> None:
        if min(self.max_steps, self.batch_size, self.eval_batch_size, self.warmup_steps) <= 0:
            raise ValueError("Training steps, batch sizes, and warmup must be positive.")
        if not self.learning_rates or any(
            not np.isfinite(rate) or rate <= 0 for rate in self.learning_rates
        ):
            raise ValueError("Learning rates must be finite and positive.")
        if len(set(self.learning_rates)) != len(self.learning_rates):
            raise ValueError("Learning rates must be unique.")
        if self.weight_decay < 0 or self.grad_clip <= 0:
            raise ValueError("Invalid weight decay or gradient clipping.")
        if self.inner_splits < 2:
            raise ValueError("At least two inner splits are required.")
        if not self.final_seeds or len(set(self.final_seeds)) != len(self.final_seeds):
            raise ValueError("Final seeds must be nonempty and unique.")
        if self.early_stopping:
            if min(self.eval_every, self.patience, self.min_steps) <= 0:
                raise ValueError("Early-stopping intervals, patience, and minimum steps must be positive.")
            if self.min_steps > self.max_steps:
                raise ValueError("Early-stopping minimum steps cannot exceed the maximum budget.")
            if self.max_steps % self.eval_every != 0 or self.min_steps % self.eval_every != 0:
                raise ValueError("Maximum and minimum steps must align with the evaluation interval.")


@dataclass
class DeepEvalResult:
    folds: list[dict] = field(default_factory=list)
    inner_scores: list[dict] = field(default_factory=list)
    inner_runs: list[dict] = field(default_factory=list)
    inner_history: list[dict] = field(default_factory=list)
    predictions: list[dict] = field(default_factory=list)
    assignments: dict[int, dict[int, int]] = field(default_factory=dict)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_json(path: Path, payload: object) -> None:
    """Write JSON atomically and durably without exposing partial contents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary_name = handle.name
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        _fsync_directory(path.parent)
    except BaseException:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def save_deep_checkpoint(
    root: Path, task: str, architecture: str, result: DeepEvalResult
) -> dict[str, object]:
    """Commit one immutable, complete-outer-fold checkpoint generation."""
    completed = sorted({int(row["test_subject"]) for row in result.folds})
    if not completed:
        raise ValueError("Refusing to checkpoint an empty deep-evaluation result.")
    generation = f"{len(completed):06d}-{uuid.uuid4().hex}"
    progress = {
        "task": task,
        "architecture": architecture,
        "generation": generation,
        "completed_outer_subjects": completed,
        "n_outer_rows": len(result.folds),
        "n_inner_rows": len(result.inner_scores),
        "n_inner_training_runs": len(result.inner_runs),
        "n_inner_history_rows": len(result.inner_history),
        "n_prediction_rows": len(result.predictions),
    }
    generations = root / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=generations))
    atomic_write_json(temporary / "result.json", asdict(result))
    atomic_write_json(temporary / "progress.json", progress)
    os.replace(temporary, generations / generation)
    _fsync_directory(generations)
    # The pointer is committed last. A crash before this leaves the prior generation resumable.
    atomic_write_json(root / "CURRENT.json", progress)
    return progress


def load_deep_checkpoint(
    root: Path, task: str, architecture: str
) -> tuple[DeepEvalResult, dict[str, object]] | None:
    """Load the last committed generation; never adopt an uncommitted partial write."""
    pointer_path = root / "CURRENT.json"
    if not pointer_path.exists():
        return None
    pointer = json.loads(pointer_path.read_text())
    if pointer.get("task") != task or pointer.get("architecture") != architecture:
        raise ValueError("Checkpoint task/architecture identity mismatch.")
    generation = pointer.get("generation")
    if not isinstance(generation, str) or Path(generation).name != generation:
        raise ValueError("Invalid checkpoint generation identifier.")
    generation_dir = root / "generations" / generation
    payload = json.loads((generation_dir / "result.json").read_text())
    progress = json.loads((generation_dir / "progress.json").read_text())
    if progress != pointer:
        raise ValueError("Checkpoint pointer and generation progress differ.")
    result = DeepEvalResult(
        folds=payload["folds"],
        inner_scores=payload["inner_scores"],
        inner_runs=payload["inner_runs"],
        inner_history=payload.get("inner_history", []),
        predictions=payload["predictions"],
        assignments={
            int(outer): {int(subject): int(fold) for subject, fold in mapping.items()}
            for outer, mapping in payload["assignments"].items()
        },
    )
    expected_counts = {
        "n_outer_rows": len(result.folds),
        "n_inner_rows": len(result.inner_scores),
        "n_inner_training_runs": len(result.inner_runs),
        "n_inner_history_rows": len(result.inner_history),
        "n_prediction_rows": len(result.predictions),
    }
    if any(progress.get(key) != value for key, value in expected_counts.items()):
        raise ValueError("Checkpoint row counts do not match its committed progress.")
    if sorted({int(row["test_subject"]) for row in result.folds}) != pointer.get(
        "completed_outer_subjects"
    ):
        raise ValueError("Checkpoint completed-subject manifest does not match its folds.")
    return result, progress


def _validate_inputs(
    X: np.ndarray, y: np.ndarray, subject_ids: np.ndarray, cfg: DeepTrainConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    subject_ids = np.asarray(subject_ids)
    if X.ndim != 3 or not np.isfinite(X).all():
        raise ValueError("X must be a finite (epochs, channels, times) array.")
    if y.ndim != 1 or subject_ids.ndim != 1 or not (len(X) == len(y) == len(subject_ids)):
        raise ValueError("X, y, and subject_ids must have compatible nonzero lengths.")
    if len(X) == 0:
        raise ValueError("The evaluation dataset is empty.")
    if not np.issubdtype(y.dtype, np.integer) or not np.issubdtype(subject_ids.dtype, np.integer):
        raise TypeError("y and subject_ids must contain integers.")
    y = y.astype(np.int64, copy=False)
    subject_ids = subject_ids.astype(np.int64, copy=False)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Stage B2 requires binary labels coded as 0 and 1.")
    if len(np.unique(subject_ids)) < cfg.inner_splits + 1:
        raise ValueError("The cohort is too small for the requested outer/inner split.")
    for subject in np.unique(subject_ids):
        if len(np.unique(y[subject_ids == subject])) != 2:
            raise ValueError(f"Subject {int(subject)} does not contain both classes.")
    return X, y, subject_ids


def train_deep_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    learning_rate: float,
    cfg: DeepTrainConfig,
    device: str,
    seed: int,
    *,
    X_validation: np.ndarray | None = None,
    y_validation: np.ndarray | None = None,
    validation_subject_ids: np.ndarray | None = None,
) -> dict[str, object]:
    """Train one classifier with optional inner-subject early stopping.

    Early stopping uses only the supplied inner-validation partition. The returned
    history contains one row per evaluation and validation subject, allowing an
    independent analyzer to reproduce every best-step decision.
    """
    if len(X_train) == 0 or set(np.unique(y_train)) != {0, 1}:
        raise ValueError("Every training partition must be nonempty and contain both classes.")
    if not np.isfinite(X_train).all():
        raise ValueError("Training data contain non-finite values.")
    if cfg.early_stopping:
        if X_validation is None or y_validation is None or validation_subject_ids is None:
            raise ValueError("Early stopping requires an inner-validation partition.")
        if not (len(X_validation) == len(y_validation) == len(validation_subject_ids)):
            raise ValueError("Inner-validation arrays have incompatible lengths.")
        if len(X_validation) == 0:
            raise ValueError("Inner-validation partition is empty.")
    set_global_seed(seed, deterministic=False)
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=cfg.weight_decay,
        betas=cfg.adam_betas,
    )
    counts = np.bincount(y_train, minlength=2).astype(np.float64)
    weights = counts.sum() / (2.0 * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    X_tensor = torch.from_numpy(np.asarray(X_train, dtype=np.float32))
    y_tensor = torch.from_numpy(np.asarray(y_train, dtype=np.int64))
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    history: list[dict[str, object]] = []
    best_mean = -np.inf
    best_step = 0
    best_subject_aucs: dict[int, float] = {}
    stale_evaluations = 0
    termination_reason = "max_steps"
    warmup = min(cfg.warmup_steps, cfg.max_steps)
    stopped_step = cfg.max_steps

    for step in range(cfg.max_steps):
        indices = rng.choice(
            len(X_train), size=cfg.batch_size, replace=len(X_train) < cfg.batch_size
        )
        inputs = X_tensor[indices].to(device)
        targets = y_tensor[indices].to(device)
        scale = float(step + 1) / float(warmup) if step < warmup else 1.0
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * scale
        logits = model(inputs)
        if logits.shape != (len(indices), 2) or not torch.isfinite(logits).all():
            raise NonFiniteTrainingError(f"Invalid or non-finite logits at training step {step}.")
        loss = F.cross_entropy(logits, targets, weight=class_weights)
        if not torch.isfinite(loss):
            raise NonFiniteTrainingError(f"Non-finite loss at training step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.grad_clip,
                error_if_nonfinite=True,
                foreach=False if device == "musa" else None,
            )
        except RuntimeError as exc:
            raise NonFiniteTrainingError(f"Non-finite gradient at training step {step}.") from exc
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise NonFiniteTrainingError(f"Non-finite parameter after training step {step}.")
        losses.append(float(loss.detach().cpu()))
        stopped_step = step + 1

        if cfg.early_stopping and stopped_step % cfg.eval_every == 0:
            _, validation_scores = evaluate_deep_model(
                model, X_validation, device, cfg.eval_batch_size
            )
            subject_aucs = {
                int(subject): float(
                    roc_auc_score(
                        y_validation[validation_subject_ids == subject],
                        validation_scores[validation_subject_ids == subject],
                    )
                )
                for subject in np.unique(validation_subject_ids)
            }
            mean_auc = float(np.mean(list(subject_aucs.values())))
            history.append(
                {
                    "step": stopped_step,
                    "mean_auc": mean_auc,
                    "subject_aucs": subject_aucs,
                }
            )
            if mean_auc > best_mean + 1e-12:
                best_mean = mean_auc
                best_step = stopped_step
                best_subject_aucs = subject_aucs
                stale_evaluations = 0
            else:
                stale_evaluations += 1
            if stopped_step >= cfg.min_steps and stale_evaluations >= cfg.patience:
                termination_reason = "patience"
                break
        model.train()

    result: dict[str, object] = {
        "final_train_loss": losses[-1],
        "mean_last10_train_loss": float(np.mean(losses[-10:])),
    }
    if cfg.early_stopping:
        if best_step == 0 or not history:
            raise RuntimeError("Early stopping produced no validation checkpoint.")
        result.update(
            {
                "best_step": best_step,
                "stopped_step": stopped_step,
                "early_stopped": termination_reason == "patience",
                "termination_reason": termination_reason,
                "best_inner_auc_mean": best_mean,
                "best_subject_aucs": best_subject_aucs,
                "validation_history": history,
            }
        )
    return result


def evaluate_deep_model(
    model: nn.Module, X: np.ndarray, device: str, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return binary predictions and positive-class probabilities in input order."""
    model.to(device).eval()
    predictions = []
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            inputs = torch.from_numpy(
                np.asarray(X[start : start + batch_size], dtype=np.float32)
            ).to(device)
            logits = model(inputs)
            if logits.ndim != 2 or logits.shape[1] != 2 or not torch.isfinite(logits).all():
                raise NonFiniteTrainingError(
                    f"Invalid or non-finite evaluation logits at batch {start}."
                )
            probs = F.softmax(logits, dim=-1)
            if not torch.isfinite(probs).all():
                raise NonFiniteTrainingError(f"Non-finite probabilities at batch {start}.")
            probabilities.append(probs[:, 1].cpu().numpy())
            predictions.append(probs.argmax(dim=-1).cpu().numpy().astype(np.int64))
    return np.concatenate(predictions), np.concatenate(probabilities)


def _fit_predict(
    model_factory: Callable[[], nn.Module],
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    learning_rate: float,
    cfg: DeepTrainConfig,
    device: str,
    seed: int,
    *,
    validation_mask: np.ndarray | None = None,
    max_steps: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    set_global_seed(seed, deterministic=False)
    model = model_factory()
    fit_cfg = replace(cfg, max_steps=max_steps) if max_steps is not None else cfg
    training = train_deep_model(
        model,
        X[train_mask],
        y[train_mask],
        learning_rate,
        fit_cfg,
        device,
        seed,
        X_validation=X[validation_mask] if validation_mask is not None else None,
        y_validation=y[validation_mask] if validation_mask is not None else None,
        validation_subject_ids=(
            subject_ids[validation_mask] if validation_mask is not None else None
        ),
    )
    y_pred, y_score = evaluate_deep_model(model, X[eval_mask], device, cfg.eval_batch_size)
    del model
    return y_pred, y_score, training


def _validate_initial_result(
    result: DeepEvalResult,
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    cfg: DeepTrainConfig,
) -> set[int]:
    """Reject partial, inconsistent, or incompatible resume state before any fitting."""
    subjects = np.unique(subject_ids)
    subject_set = {int(subject) for subject in subjects}
    completed = sorted({int(row["test_subject"]) for row in result.folds})
    if not completed:
        if (
            result.inner_scores
            or result.inner_runs
            or result.inner_history
            or result.predictions
            or result.assignments
        ):
            raise ValueError("Resume state contains non-final rows without a complete outer fold.")
        return set()
    if not set(completed).issubset(subject_set):
        raise ValueError("Resume state contains subjects outside the requested cohort.")
    if set(result.assignments) != set(completed):
        raise ValueError("Resume assignments do not exactly match completed outer subjects.")
    for name in ("inner_scores", "inner_runs", "inner_history"):
        if any(int(row["outer_subject"]) not in completed for row in getattr(result, name)):
            raise ValueError(f"Resume {name} contain an incomplete outer subject.")
    if any(int(row["test_subject"]) not in completed for row in result.predictions):
        raise ValueError("Resume predictions contain an incomplete outer subject.")

    rates = set(cfg.learning_rates)
    expected_seeds = set(cfg.final_seeds)
    for outer in completed:
        folds = [row for row in result.folds if int(row["test_subject"]) == outer]
        if len(folds) != len(expected_seeds) or {int(row["final_seed"]) for row in folds} != expected_seeds:
            raise ValueError(f"Resume outer subject {outer} has missing or duplicate final seeds.")
        selected = {float(row["selected_learning_rate"]) for row in folds}
        if len(selected) != 1 or not selected.issubset(rates):
            raise ValueError(f"Resume outer subject {outer} has inconsistent learning-rate selection.")
        assignments = make_inner_fold_assignments(
            subjects, outer, cfg.inner_splits, cfg.split_seed
        )
        if result.assignments[outer] != assignments:
            raise ValueError(f"Resume inner assignments differ for outer subject {outer}.")
        inner_runs = [row for row in result.inner_runs if int(row["outer_subject"]) == outer]
        run_keys = {(int(row["inner_fold"]), float(row["learning_rate"])) for row in inner_runs}
        if len(inner_runs) != cfg.inner_splits * len(rates) or len(run_keys) != len(inner_runs):
            raise ValueError(f"Resume outer subject {outer} has incomplete inner training runs.")
        if cfg.early_stopping:
            selected_steps = {int(row["selected_steps"]) for row in folds}
            if len(selected_steps) != 1:
                raise ValueError(f"Resume outer subject {outer} has inconsistent final budgets.")
            selected_rate = next(iter(selected))
            selected_best_steps = []
            for run in inner_runs:
                inner_fold = int(run["inner_fold"])
                rate = float(run["learning_rate"])
                best_step = int(run["best_step"])
                stopped_step = int(run["stopped_step"])
                if not (cfg.eval_every <= best_step <= stopped_step <= cfg.max_steps):
                    raise ValueError("Resume contains an invalid early-stopping step.")
                expected_steps = list(range(cfg.eval_every, stopped_step + 1, cfg.eval_every))
                history = [
                    row
                    for row in result.inner_history
                    if int(row["outer_subject"]) == outer
                    and int(row["inner_fold"]) == inner_fold
                    and float(row["learning_rate"]) == rate
                ]
                validation_subjects = sorted(
                    subject for subject, fold in assignments.items() if fold == inner_fold
                )
                means = []
                for step in expected_steps:
                    point = [row for row in history if int(row["step"]) == step]
                    if len(point) != len(validation_subjects) or {
                        int(row["inner_subject"]) for row in point
                    } != set(validation_subjects):
                        raise ValueError("Resume early-stopping history is incomplete or duplicated.")
                    mean = float(np.mean([float(row["score"]) for row in point]))
                    if any(not np.isclose(float(row["mean_auc"]), mean, rtol=0, atol=1e-12) for row in point):
                        raise ValueError("Resume early-stopping mean AUC is inconsistent.")
                    means.append((step, mean))
                if not means or means[-1][0] != stopped_step:
                    raise ValueError("Resume early-stopping stopped step lacks a complete history.")
                replay_best = -np.inf
                replay_step = 0
                stale = 0
                replay_reason = "max_steps"
                for step, mean in means:
                    if mean > replay_best + 1e-12:
                        replay_best = mean
                        replay_step = step
                        stale = 0
                    else:
                        stale += 1
                    if step >= cfg.min_steps and stale >= cfg.patience:
                        replay_reason = "patience"
                        break
                if (replay_step, replay_best) != (best_step, float(run["best_inner_auc_mean"])):
                    raise ValueError("Resume early-stopping best checkpoint does not replay exactly.")
                if replay_reason != run["termination_reason"] or bool(run["early_stopped"]) != (
                    replay_reason == "patience"
                ):
                    raise ValueError("Resume early-stopping termination metadata is inconsistent.")
                best_scores = {
                    int(row["inner_subject"]): float(row["score"])
                    for row in history
                    if int(row["step"]) == best_step
                }
                selected_scores = [
                    row
                    for row in result.inner_scores
                    if int(row["outer_subject"]) == outer
                    and int(row["inner_fold"]) == inner_fold
                    and float(row["learning_rate"]) == rate
                ]
                if any(
                    int(row["best_step"]) != best_step
                    or float(row["score"]) != best_scores[int(row["inner_subject"])]
                    for row in selected_scores
                ):
                    raise ValueError("Resume inner scores differ from the best checkpoint.")
                if rate == selected_rate:
                    selected_best_steps.append(best_step)
            if int(np.median(selected_best_steps)) != next(iter(selected_steps)):
                raise ValueError("Resume final budget is not the median selected inner best step.")
        elif result.inner_history:
            raise ValueError("Fixed-budget resume state unexpectedly contains early-stopping history.")
        inner_scores = [row for row in result.inner_scores if int(row["outer_subject"]) == outer]
        score_keys = {
            (int(row["inner_fold"]), int(row["inner_subject"]), float(row["learning_rate"]))
            for row in inner_scores
        }
        expected_scores = (len(subjects) - 1) * len(rates)
        if len(inner_scores) != expected_scores or len(score_keys) != len(inner_scores):
            raise ValueError(f"Resume outer subject {outer} has incomplete inner-subject scores.")
        expected_positions = np.flatnonzero(subject_ids == outer).tolist()
        for seed in cfg.final_seeds:
            predictions = sorted(
                (
                    row
                    for row in result.predictions
                    if int(row["test_subject"]) == outer and int(row["final_seed"]) == seed
                ),
                key=lambda row: int(row["sample_index"]),
            )
            if [int(row["sample_index"]) for row in predictions] != expected_positions:
                raise ValueError(f"Resume predictions are incomplete for outer {outer}, seed {seed}.")
            if any(int(row["y_true"]) != int(y[index]) for row, index in zip(
                predictions, expected_positions, strict=True
            )):
                raise ValueError("Resume prediction labels differ from the evaluation dataset.")
    return set(completed)


def nested_deep_loso(
    model_factory: Callable[[], nn.Module],
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    cfg: DeepTrainConfig | None = None,
    *,
    device: str = "cpu",
    verbose: bool = False,
    initial_result: DeepEvalResult | None = None,
    checkpoint_callback: Callable[[DeepEvalResult], None] | None = None,
) -> DeepEvalResult:
    """Tune/refit each outer fold, optionally resuming only committed complete folds."""
    cfg = cfg or DeepTrainConfig()
    X, y, subject_ids = _validate_inputs(X, y, subject_ids, cfg)
    subjects = np.unique(subject_ids)
    learning_rates = tuple(sorted(cfg.learning_rates))
    result = initial_result if initial_result is not None else DeepEvalResult()
    completed = _validate_initial_result(result, X, y, subject_ids, cfg)

    for outer_subject in subjects:
        if int(outer_subject) in completed:
            if verbose:
                print(f"Deep outer={int(outer_subject)} restored from checkpoint", flush=True)
            continue
        outer_test = subject_ids == outer_subject
        outer_train = ~outer_test
        assignments = make_inner_fold_assignments(
            subjects, int(outer_subject), cfg.inner_splits, cfg.split_seed
        )
        result.assignments[int(outer_subject)] = assignments
        per_rate_scores = {rate: [] for rate in learning_rates}
        per_rate_best_steps = {rate: [] for rate in learning_rates}

        for inner_fold in range(cfg.inner_splits):
            validation_subjects = sorted(
                subject for subject, fold in assignments.items() if fold == inner_fold
            )
            inner_valid = outer_train & np.isin(subject_ids, validation_subjects)
            inner_train = outer_train & ~inner_valid
            if not inner_valid.any() or not inner_train.any():
                raise ValueError("Empty inner training or validation partition.")
            for rate in learning_rates:
                _, scores, training = _fit_predict(
                    model_factory,
                    X,
                    y,
                    subject_ids,
                    inner_train,
                    inner_valid,
                    rate,
                    cfg,
                    device,
                    cfg.inner_seed,
                    validation_mask=inner_valid if cfg.early_stopping else None,
                )
                training = dict(training)
                history = training.pop("validation_history", [])
                best_subject_aucs = training.pop("best_subject_aucs", {})
                result.inner_runs.append(
                    {
                        "outer_subject": int(outer_subject),
                        "inner_fold": inner_fold,
                        "learning_rate": rate,
                        "inner_seed": cfg.inner_seed,
                        "n_train": int(inner_train.sum()),
                        "n_validation": int(inner_valid.sum()),
                        **training,
                    }
                )
                for point in history:
                    for validation_subject, score in point["subject_aucs"].items():
                        result.inner_history.append(
                            {
                                "outer_subject": int(outer_subject),
                                "inner_fold": inner_fold,
                                "inner_subject": int(validation_subject),
                                "learning_rate": rate,
                                "inner_seed": cfg.inner_seed,
                                "step": int(point["step"]),
                                "mean_auc": float(point["mean_auc"]),
                                "score": float(score),
                            }
                        )
                valid_y = y[inner_valid]
                valid_subjects = subject_ids[inner_valid]
                for validation_subject in validation_subjects:
                    subject_mask = valid_subjects == validation_subject
                    score = (
                        float(best_subject_aucs[validation_subject])
                        if cfg.early_stopping
                        else float(roc_auc_score(valid_y[subject_mask], scores[subject_mask]))
                    )
                    per_rate_scores[rate].append(score)
                    result.inner_scores.append(
                        {
                            "outer_subject": int(outer_subject),
                            "inner_fold": inner_fold,
                            "inner_subject": int(validation_subject),
                            "learning_rate": rate,
                            "inner_seed": cfg.inner_seed,
                            "selection_metric": "auc",
                            "score": score,
                            "n_train": int(inner_train.sum()),
                            "n_validation": int(subject_mask.sum()),
                            **(
                                {"best_step": int(training["best_step"])}
                                if cfg.early_stopping
                                else {}
                            ),
                        }
                    )
                if cfg.early_stopping:
                    per_rate_best_steps[rate].append(int(training["best_step"]))
            if verbose:
                print(
                    f"Deep outer={int(outer_subject)} inner={inner_fold} complete", flush=True
                )

        aggregates = {
            rate: (float(np.mean(scores)), float(np.std(scores, ddof=1)))
            for rate, scores in per_rate_scores.items()
        }
        best = max(mean for mean, _ in aggregates.values())
        selected_rate = next(
            rate
            for rate, (mean, _) in sorted(aggregates.items())
            if np.isclose(mean, best, rtol=0, atol=1e-12)
        )
        selected_mean, selected_std = aggregates[selected_rate]
        selected_steps = (
            int(np.median(per_rate_best_steps[selected_rate]))
            if cfg.early_stopping
            else cfg.max_steps
        )
        test_positions = np.flatnonzero(outer_test)
        y_test = y[outer_test]

        for final_seed in cfg.final_seeds:
            y_pred, y_score, training = _fit_predict(
                model_factory,
                X,
                y,
                subject_ids,
                outer_train,
                outer_test,
                selected_rate,
                replace(cfg, early_stopping=False, max_steps=selected_steps),
                device,
                final_seed,
            )
            result.folds.append(
                {
                    "test_subject": int(outer_subject),
                    "final_seed": final_seed,
                    "selected_learning_rate": selected_rate,
                    "selected_steps": selected_steps,
                    "inner_score_mean": selected_mean,
                    "inner_score_std": selected_std,
                    "n_train": int(outer_train.sum()),
                    "n_test": int(outer_test.sum()),
                    "n_train_positive": int(y[outer_train].sum()),
                    "n_test_positive": int(y_test.sum()),
                    **training,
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
                        "test_subject": int(outer_subject),
                        "final_seed": final_seed,
                        "sample_index": int(sample_index),
                        "y_true": int(truth),
                        "y_pred": int(prediction),
                        "y_score": float(score),
                    }
                )
        if verbose:
            fold_aucs = [
                row["auc"] for row in result.folds if row["test_subject"] == outer_subject
            ]
            print(
                f"Deep outer={int(outer_subject)} selected_lr={selected_rate:g} "
                f"selected_steps={selected_steps} mean_seed_AUC={np.mean(fold_aucs):.6f}",
                flush=True,
            )
        if checkpoint_callback is not None:
            checkpoint_callback(result)

    return result

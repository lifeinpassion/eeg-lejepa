"""Independently validate and summarize Stage C2 nested early-stopping runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from eeg_slm.eval.fbcsp import make_inner_fold_assignments
from eeg_slm.eval.nested_deep import atomic_write_json

METRICS = ("accuracy", "balanced_accuracy", "auc")
FULL_SUBJECTS = list(range(1, 21))
FULL_TASKS = ["left_right", "rest_vs_activity"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-run", type=Path, required=True)
    parser.add_argument(
        "--pretrained-run",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Pretrained supervised-JEPA run; repeat for every checkpoint.",
    )
    parser.add_argument(
        "--baseline-run",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Random-initialized non-JEPA baseline; repeat for EEGNet/ShallowConvNet.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allow-smoke", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".pending")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _close(left: Any, right: Any) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-12)


def _labeled_path(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label or not path:
        raise ValueError(f"Expected LABEL=PATH, received: {value}")
    return label, Path(path).resolve()


def _validate_snapshots(run_dir: Path, metadata: dict[str, Any]) -> int:
    config_path = Path(metadata["config_path"])
    for relative, expected in metadata["code_sha256"].items():
        snapshot = (
            run_dir / "code_snapshot/configs" / config_path.name
            if relative == str(config_path)
            else run_dir / "code_snapshot" / relative
        )
        if not snapshot.is_file() or _sha256(snapshot) != expected:
            raise ValueError(f"Missing or modified source snapshot: {snapshot}")
    return len(metadata["code_sha256"])


def _data_signature(metadata: dict[str, Any]) -> list[tuple[Any, ...]]:
    return sorted(
        (
            Path(item["path"]).parent.name,
            Path(item["path"]).name,
            int(item["bytes"]),
            item["sha256"],
        )
        for item in metadata["data_files"]
    )


def _load_run(
    run_dir: Path,
    *,
    label: str,
    expected_initialization: str,
    expected_architecture: str,
    allow_smoke: bool,
) -> dict[str, Any]:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError(f"Incomplete run: {run_dir}")
    if not allow_smoke and metadata.get("analysis_role") == "smoke_validation":
        raise ValueError(f"Smoke run cannot enter full evidence: {run_dir}")
    if metadata.get("initialization") != expected_initialization:
        raise ValueError(f"Unexpected initialization for {label}: {metadata.get('initialization')}")
    if metadata.get("architectures") != [expected_architecture]:
        raise ValueError(f"Unexpected architecture list for {label}: {metadata.get('architectures')}")
    subjects = [int(value) for value in metadata["subjects"]]
    tasks = list(metadata["tasks"])
    if not allow_smoke and (subjects != FULL_SUBJECTS or tasks != FULL_TASKS):
        raise ValueError(f"Full Stage C2 requires subjects 1-20 and both tasks: {label}")
    cfg = metadata["training_config"]
    if not cfg.get("early_stopping"):
        raise ValueError(f"Stage C2 run lacks early stopping: {label}")
    if not allow_smoke:
        if (
            metadata.get("device") != "cuda"
            or metadata.get("deterministic_algorithms") is not True
            or metadata.get("cublas_workspace_config") != ":4096:8"
        ):
            raise ValueError(f"Full Stage C2 requires the validated deterministic-CUDA mode: {label}")
        expected = {
            "max_steps": 300,
            "eval_every": 10,
            "patience": 5,
            "min_steps": 50,
            "inner_splits": 3,
            "split_seed": 20261219,
            "inner_seed": 3001,
            "final_seeds": [3001, 3002, 3003],
            "learning_rates": [0.0001, 0.0005, 0.001],
        }
        for key, value in expected.items():
            if cfg.get(key) != value:
                raise ValueError(f"Frozen C2 setting mismatch for {label}: {key}={cfg.get(key)}")
    run = {
        "path": run_dir,
        "label": label,
        "metadata": metadata,
        "outer": _rows(run_dir / "outer_folds.csv"),
        "inner_scores": _rows(run_dir / "inner_scores.csv"),
        "inner_runs": _rows(run_dir / "inner_training_runs.csv"),
        "history": _rows(run_dir / "inner_validation_history.csv"),
        "predictions": _rows(run_dir / "predictions.csv"),
        "summary": _rows(run_dir / "summary.csv"),
        "assignments": json.loads((run_dir / "inner_fold_assignments.json").read_text()),
    }
    for name in ("outer", "inner_scores", "inner_runs", "history", "predictions", "summary"):
        for row in run[name]:
            if row["architecture"] != expected_architecture:
                raise ValueError(f"Unexpected architecture in {name} for {label}")
            if row["initialization"] != expected_initialization:
                raise ValueError(f"Unexpected initialization in {name} for {label}")
    run["n_snapshot_hashes"] = _validate_snapshots(run_dir, metadata)
    _validate_traces(run)
    return run


def _validate_traces(run: dict[str, Any]) -> None:
    label = run["label"]
    metadata = run["metadata"]
    subjects = [int(value) for value in metadata["subjects"]]
    tasks = list(metadata["tasks"])
    cfg = metadata["training_config"]
    rates = sorted(float(value) for value in cfg["learning_rates"])
    seeds = [int(value) for value in cfg["final_seeds"]]
    n_splits = int(cfg["inner_splits"])
    eval_every = int(cfg["eval_every"])
    max_steps = int(cfg["max_steps"])
    min_steps = int(cfg["min_steps"])
    patience = int(cfg["patience"])

    expected_counts = {
        "outer": len(tasks) * len(subjects) * len(seeds),
        "inner_scores": len(tasks) * len(subjects) * (len(subjects) - 1) * len(rates),
        "inner_runs": len(tasks) * len(subjects) * n_splits * len(rates),
    }
    for name, expected in expected_counts.items():
        if len(run[name]) != expected:
            raise ValueError(f"{label}: {name} count {len(run[name])} != {expected}")
    if len(run["predictions"]) != int(metadata["n_prediction_rows"]):
        raise ValueError(f"{label}: prediction count differs from metadata")

    outer_by_key: dict[tuple[str, int, int], dict[str, str]] = {}
    for row in run["outer"]:
        key = (row["task"], int(row["test_subject"]), int(row["final_seed"]))
        if key in outer_by_key:
            raise ValueError(f"{label}: duplicate outer row {key}")
        outer_by_key[key] = row
    expected_outer = {(task, subject, seed) for task in tasks for subject in subjects for seed in seeds}
    if set(outer_by_key) != expected_outer:
        raise ValueError(f"{label}: outer rows do not exactly cover task/subject/seed combinations")

    prediction_groups: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    prediction_identities: dict[tuple[str, int, int], set[tuple[int, int]]] = defaultdict(set)
    for row in run["predictions"]:
        key = (row["task"], int(row["test_subject"]), int(row["final_seed"]))
        identity = (int(row["sample_index"]), int(row["y_true"]))
        if identity in prediction_identities[key]:
            raise ValueError(f"{label}: duplicate prediction identity {key + identity}")
        prediction_identities[key].add(identity)
        prediction_groups[key].append(row)
    run["prediction_identities"] = prediction_identities

    for key, fold in outer_by_key.items():
        predictions = sorted(prediction_groups.get(key, []), key=lambda row: int(row["sample_index"]))
        if not predictions:
            raise ValueError(f"{label}: missing predictions for {key}")
        truth = np.asarray([int(row["y_true"]) for row in predictions])
        pred = np.asarray([int(row["y_pred"]) for row in predictions])
        score = np.asarray([float(row["y_score"]) for row in predictions])
        if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
            raise ValueError(f"{label}: invalid probabilities for {key}")
        expected = {
            "accuracy": accuracy_score(truth, pred),
            "balanced_accuracy": balanced_accuracy_score(truth, pred),
            "auc": roc_auc_score(truth, score),
        }
        for metric, value in expected.items():
            if not _close(fold[metric], value):
                raise ValueError(f"{label}: outer {metric} does not recompute for {key}")
        if int(fold["n_test"]) != len(predictions):
            raise ValueError(f"{label}: outer n_test mismatch for {key}")

    runs_by_group: dict[tuple[str, int], dict[tuple[int, float], dict[str, str]]] = defaultdict(dict)
    for row in run["inner_runs"]:
        group = (row["task"], int(row["outer_subject"]))
        key = (int(row["inner_fold"]), float(row["learning_rate"]))
        if key in runs_by_group[group]:
            raise ValueError(f"{label}: duplicate inner run {group + key}")
        runs_by_group[group][key] = row

    scores_by_group: dict[tuple[str, int, float], list[dict[str, str]]] = defaultdict(list)
    score_keys = set()
    for row in run["inner_scores"]:
        key = (
            row["task"],
            int(row["outer_subject"]),
            int(row["inner_fold"]),
            int(row["inner_subject"]),
            float(row["learning_rate"]),
        )
        if key in score_keys:
            raise ValueError(f"{label}: duplicate inner score {key}")
        score_keys.add(key)
        scores_by_group[(row["task"], key[1], key[-1])].append(row)

    history_by_run: dict[tuple[str, int, int, float], list[dict[str, str]]] = defaultdict(list)
    history_keys = set()
    for row in run["history"]:
        key = (
            row["task"],
            int(row["outer_subject"]),
            int(row["inner_fold"]),
            int(row["inner_subject"]),
            float(row["learning_rate"]),
            int(row["step"]),
        )
        if key in history_keys:
            raise ValueError(f"{label}: duplicate validation-history row {key}")
        history_keys.add(key)
        history_by_run[(row["task"], key[1], key[2], key[4])].append(row)

    for task in tasks:
        for outer in subjects:
            group = (task, outer)
            expected_run_keys = {(fold, rate) for fold in range(n_splits) for rate in rates}
            if set(runs_by_group[group]) != expected_run_keys:
                raise ValueError(f"{label}: incomplete inner runs for {group}")
            assignments = make_inner_fold_assignments(
                np.asarray(subjects), outer, n_splits, int(cfg["split_seed"])
            )
            serialized = {str(subject): fold for subject, fold in assignments.items()}
            if run["assignments"].get(task, {}).get(str(outer)) != serialized:
                raise ValueError(f"{label}: inner assignments differ for {group}")

            for (inner_fold, rate), inner_run in sorted(runs_by_group[group].items()):
                validation_subjects = sorted(
                    subject for subject, fold in assignments.items() if fold == inner_fold
                )
                history = history_by_run[(task, outer, inner_fold, rate)]
                stopped_step = int(inner_run["stopped_step"])
                best_step = int(inner_run["best_step"])
                if not (eval_every <= best_step <= stopped_step <= max_steps):
                    raise ValueError(f"{label}: invalid best/stopped steps for {group}, fold {inner_fold}, LR {rate}")
                expected_steps = list(range(eval_every, stopped_step + 1, eval_every))
                points: list[tuple[int, float, dict[int, float]]] = []
                for step in expected_steps:
                    point = [row for row in history if int(row["step"]) == step]
                    if len(point) != len(validation_subjects) or {
                        int(row["inner_subject"]) for row in point
                    } != set(validation_subjects):
                        raise ValueError(f"{label}: incomplete history for {group}, fold {inner_fold}, LR {rate}, step {step}")
                    subject_scores = {int(row["inner_subject"]): float(row["score"]) for row in point}
                    if not all(np.isfinite(value) and 0 <= value <= 1 for value in subject_scores.values()):
                        raise ValueError(f"{label}: invalid inner AUC for {group}")
                    mean_auc = float(np.mean(list(subject_scores.values())))
                    if any(not _close(row["mean_auc"], mean_auc) for row in point):
                        raise ValueError(f"{label}: inconsistent history mean for {group}")
                    points.append((step, mean_auc, subject_scores))
                actual_steps = sorted({int(row["step"]) for row in history})
                if actual_steps != expected_steps:
                    raise ValueError(f"{label}: missing or future history steps for {group}")

                replay_best = -np.inf
                replay_step = 0
                stale = 0
                reason = "max_steps"
                for step, mean_auc, _ in points:
                    if mean_auc > replay_best + 1e-12:
                        replay_best = mean_auc
                        replay_step = step
                        stale = 0
                    else:
                        stale += 1
                    if step >= min_steps and stale >= patience:
                        reason = "patience"
                        break
                if replay_step != best_step or not _close(replay_best, inner_run["best_inner_auc_mean"]):
                    raise ValueError(f"{label}: best checkpoint does not replay for {group}, fold {inner_fold}, LR {rate}")
                if reason != inner_run["termination_reason"]:
                    raise ValueError(f"{label}: termination reason mismatch for {group}")
                if (inner_run["early_stopped"] == "True") != (reason == "patience"):
                    raise ValueError(f"{label}: early_stopped flag mismatch for {group}")
                best_scores = next(scores for step, _, scores in points if step == best_step)
                selected_scores = [
                    row for row in scores_by_group[(task, outer, rate)]
                    if int(row["inner_fold"]) == inner_fold
                ]
                if len(selected_scores) != len(validation_subjects):
                    raise ValueError(f"{label}: incomplete selected inner scores for {group}")
                for score_row in selected_scores:
                    subject = int(score_row["inner_subject"])
                    if int(score_row["best_step"]) != best_step or not _close(
                        score_row["score"], best_scores[subject]
                    ):
                        raise ValueError(f"{label}: inner score is not from the best checkpoint for {group}")

            aggregates: dict[float, tuple[float, float]] = {}
            for rate in rates:
                values = scores_by_group[(task, outer, rate)]
                if len(values) != len(subjects) - 1:
                    raise ValueError(f"{label}: incomplete per-rate scores for {group}, LR {rate}")
                array = np.asarray([float(row["score"]) for row in values])
                aggregates[rate] = (float(array.mean()), float(array.std(ddof=1)))
            best = max(mean for mean, _ in aggregates.values())
            selected_rate = next(
                rate for rate, (mean, _) in sorted(aggregates.items())
                if math.isclose(mean, best, rel_tol=0, abs_tol=1e-12)
            )
            selected_best_steps = [
                int(runs_by_group[group][(fold, selected_rate)]["best_step"])
                for fold in range(n_splits)
            ]
            selected_steps = int(np.median(selected_best_steps))
            for seed in seeds:
                fold = outer_by_key[(task, outer, seed)]
                if not _close(fold["selected_learning_rate"], selected_rate):
                    raise ValueError(f"{label}: learning-rate selection mismatch for {group}")
                if int(fold["selected_steps"]) != selected_steps:
                    raise ValueError(f"{label}: final budget is not median selected inner best step for {group}")
                if not _close(fold["inner_score_mean"], aggregates[selected_rate][0]) or not _close(
                    fold["inner_score_std"], aggregates[selected_rate][1]
                ):
                    raise ValueError(f"{label}: selected inner aggregate mismatch for {group}")

    expected_summary = {
        (task, level, seed)
        for task in tasks
        for level, seed_values in (("seed_specific", seeds), ("seed_averaged_subject", [None]))
        for seed in seed_values
    }
    actual_summary = {
        (row["task"], row["summary_level"], int(row["final_seed"]) if row["final_seed"] else None)
        for row in run["summary"]
    }
    if actual_summary != expected_summary or len(run["summary"]) != len(expected_summary):
        raise ValueError(f"{label}: summary rows missing or duplicated")
    for task in tasks:
        for seed in seeds:
            values = [outer_by_key[(task, subject, seed)] for subject in subjects]
            row = next(
                row for row in run["summary"]
                if row["task"] == task and row["summary_level"] == "seed_specific"
                and int(row["final_seed"]) == seed
            )
            _validate_summary_row(label, row, values)
        values = []
        for subject in subjects:
            folds = [outer_by_key[(task, subject, seed)] for seed in seeds]
            values.append({metric: float(np.mean([float(row[metric]) for row in folds])) for metric in METRICS})
        row = next(
            row for row in run["summary"]
            if row["task"] == task and row["summary_level"] == "seed_averaged_subject"
        )
        _validate_summary_row(label, row, values)
    run["outer_by_key"] = outer_by_key


def _validate_summary_row(label: str, row: dict[str, str], values: list[dict[str, Any]]) -> None:
    if int(row["n_subjects"]) != len(values):
        raise ValueError(f"{label}: summary subject count mismatch")
    for metric in METRICS:
        array = np.asarray([float(value[metric]) for value in values])
        if not _close(row[f"mean_{metric}"], array.mean()) or not _close(
            row[f"std_{metric}"], array.std(ddof=1)
        ):
            raise ValueError(f"{label}: summary {metric} mismatch for {row['task']}")


def _validate_protocol_identity(reference: dict[str, Any], other: dict[str, Any]) -> None:
    left = reference["metadata"]
    right = other["metadata"]
    keys = (
        "subjects", "tasks", "protocol", "protocol_config", "training_config",
        "effective_warmup_steps", "architecture_config", "preprocessing", "task_datasets",
        "device", "deterministic_algorithms", "cublas_workspace_config",
        "python", "torch_version", "numpy_version", "sklearn_version", "mne_version",
        "hardware",
    )
    mismatches = [key for key in keys if left.get(key) != right.get(key)]
    if mismatches:
        raise ValueError(f"Protocol identity mismatch {reference['label']} vs {other['label']}: {mismatches}")
    if reference["assignments"] != other["assignments"]:
        raise ValueError(f"Inner assignments differ: {reference['label']} vs {other['label']}")
    if _data_signature(left) != _data_signature(right):
        raise ValueError(f"EDF identities differ: {reference['label']} vs {other['label']}")
    if reference["prediction_identities"] != other["prediction_identities"]:
        raise ValueError(f"Prediction sample/label identities differ: {reference['label']} vs {other['label']}")
    left_sources = {key: value for key, value in left["code_sha256"].items() if key.startswith("src/")}
    right_sources = {key: value for key, value in right["code_sha256"].items() if key.startswith("src/")}
    if left_sources != right_sources:
        raise ValueError(f"Scientific source hashes differ: {reference['label']} vs {other['label']}")
    left_config = left["code_sha256"][left["config_path"]]
    right_config = right["code_sha256"][right["config_path"]]
    if left_config != right_config:
        raise ValueError(f"Frozen YAML differs: {reference['label']} vs {other['label']}")


def _subject_values(run: dict[str, Any], task: str, subject: int) -> dict[str, float]:
    seeds = [int(value) for value in run["metadata"]["training_config"]["final_seeds"]]
    rows = [run["outer_by_key"][(task, subject, seed)] for seed in seeds]
    return {metric: float(np.mean([float(row[metric]) for row in rows])) for metric in METRICS}


def main() -> None:
    args = parse_args()
    random = _load_run(
        args.random_run.resolve(), label="random_supervised_jepa",
        expected_initialization="random", expected_architecture="supervised_jepa",
        allow_smoke=args.allow_smoke,
    )
    runs = [random]
    seen_labels = {random["label"]}
    for value in args.pretrained_run:
        label, path = _labeled_path(value)
        if label in seen_labels:
            raise ValueError(f"Duplicate run label: {label}")
        run = _load_run(
            path, label=label, expected_initialization="pretrained",
            expected_architecture="supervised_jepa", allow_smoke=args.allow_smoke,
        )
        reference = run["metadata"].get("reference_checkpoint") or {}
        if reference.get("weights_loaded_into_supervised_model") is not True:
            raise ValueError(f"Pretrained weights were not loaded for {label}")
        if reference.get("n_loaded_encoder_tensors") != 19:
            raise ValueError(f"Incomplete encoder loading metadata for {label}")
        if not run["metadata"]["model_details"]["supervised_jepa"].get("all_parameters_trainable"):
            raise ValueError(f"Not all parameters are trainable for {label}")
        runs.append(run)
        seen_labels.add(label)
    for value in args.baseline_run:
        label, path = _labeled_path(value)
        if label in seen_labels:
            raise ValueError(f"Duplicate run label: {label}")
        architecture = "eegnet" if "eegnet" in label else "shallow_convnet" if "shallow" in label else ""
        if not architecture:
            raise ValueError(f"Baseline label must identify eegnet or shallow_convnet: {label}")
        runs.append(_load_run(
            path, label=label, expected_initialization="random",
            expected_architecture=architecture, allow_smoke=args.allow_smoke,
        ))
        seen_labels.add(label)
    if not args.allow_smoke and (len(args.pretrained_run) != 7 or len(args.baseline_run) != 2):
        raise ValueError("Full Stage C2 requires seven pretrained runs and EEGNet/ShallowConvNet baselines")
    for run in runs[1:]:
        _validate_protocol_identity(random, run)

    subjects = [int(value) for value in random["metadata"]["subjects"]]
    tasks = list(random["metadata"]["tasks"])
    final_seeds = [int(value) for value in random["metadata"]["training_config"]["final_seeds"]]
    subject_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    paired_subject_rows: list[dict[str, Any]] = []
    paired_summary_rows: list[dict[str, Any]] = []
    for run in runs:
        metadata = run["metadata"]
        reference = metadata.get("reference_checkpoint") or {}
        for task in tasks:
            task_values = []
            for subject in subjects:
                values = _subject_values(run, task, subject)
                task_values.append(values)
                subject_rows.append({
                    "run_label": run["label"], "task": task, "test_subject": subject,
                    "architecture": metadata["architectures"][0],
                    "initialization": metadata["initialization"],
                    "reference_checkpoint_sha256": reference.get("sha256", ""),
                    **values,
                })
                if metadata["initialization"] == "pretrained":
                    control = _subject_values(random, task, subject)
                    paired_subject_rows.append({
                        "run_label": run["label"], "task": task, "test_subject": subject,
                        "reference_checkpoint_sha256": reference["sha256"],
                        **{f"random_{metric}": control[metric] for metric in METRICS},
                        **{f"pretrained_{metric}": values[metric] for metric in METRICS},
                        **{
                            f"delta_pretrained_minus_random_{metric}": values[metric] - control[metric]
                            for metric in METRICS
                        },
                    })
            summary = {
                "run_label": run["label"], "task": task,
                "architecture": metadata["architectures"][0],
                "initialization": metadata["initialization"],
                "reference_checkpoint_sha256": reference.get("sha256", ""),
                "n_subjects": len(subjects), "n_final_seeds": len(final_seeds),
                "aggregation": "Mean final-seed metrics within subject, then subject summaries",
            }
            for metric in METRICS:
                array = np.asarray([value[metric] for value in task_values])
                summary[f"mean_{metric}"] = float(array.mean())
                summary[f"std_{metric}"] = float(array.std(ddof=1))
            summary_rows.append(summary)

    for run in runs:
        if run["metadata"]["initialization"] != "pretrained":
            continue
        for task in tasks:
            rows = [row for row in paired_subject_rows if row["run_label"] == run["label"] and row["task"] == task]
            deltas = np.asarray([row["delta_pretrained_minus_random_auc"] for row in rows])
            paired_summary_rows.append({
                "run_label": run["label"], "task": task,
                "reference_checkpoint_sha256": run["metadata"]["reference_checkpoint"]["sha256"],
                "n_subjects": len(rows),
                "mean_random_auc": float(np.mean([row["random_auc"] for row in rows])),
                "mean_pretrained_auc": float(np.mean([row["pretrained_auc"] for row in rows])),
                "mean_delta_auc": float(deltas.mean()),
                "sd_delta_auc_across_subjects": float(deltas.std(ddof=1)),
                "median_delta_auc": float(np.median(deltas)),
                "min_delta_auc": float(deltas.min()), "max_delta_auc": float(deltas.max()),
                "n_subjects_pretrained_auc_higher": int(np.count_nonzero(deltas > 0)),
                "mean_delta_accuracy_pp_secondary": float(np.mean([
                    100 * row["delta_pretrained_minus_random_accuracy"] for row in rows
                ])),
                "mean_delta_balanced_accuracy_pp_secondary": float(np.mean([
                    100 * row["delta_pretrained_minus_random_balanced_accuracy"] for row in rows
                ])),
            })

    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(out_dir / "subject_metrics.csv", subject_rows)
    _write_csv(out_dir / "run_summary.csv", summary_rows)
    if paired_subject_rows:
        _write_csv(out_dir / "paired_initialization_subjects.csv", paired_subject_rows)
        _write_csv(out_dir / "paired_initialization_summary.csv", paired_summary_rows)
    input_paths = [
        run["path"] / name
        for run in runs
        for name in (
            "metadata.json", "outer_folds.csv", "inner_scores.csv", "inner_training_runs.csv",
            "inner_validation_history.csv", "predictions.csv", "summary.csv", "inner_fold_assignments.json",
        )
    ]
    report = {
        "status": "passed",
        "analysis_role": "smoke_validation" if args.allow_smoke else "retrospective_stage_c2_deep_analysis",
        "primary_endpoint": "Subject-level AUC after averaging downstream final seeds within subject",
        "statistical_unit": "subject",
        "inference_policy": "Retrospective descriptive analysis; no p-values or confirmatory claims",
        "runs": [run["label"] for run in runs],
        "n_runs": len(runs),
        "n_outer_metrics_recomputed": sum(len(run["outer"]) for run in runs),
        "n_inner_runs_replayed": sum(len(run["inner_runs"]) for run in runs),
        "n_inner_selections_recomputed": sum(len(run["outer"]) // len(final_seeds) for run in runs),
        "n_predictions_checked": sum(len(run["predictions"]) for run in runs),
        "n_snapshot_hashes_checked": sum(run["n_snapshot_hashes"] for run in runs),
        "prediction_identities_match_shared_control": True,
        "final_budget_rule": "Median of three selected-learning-rate inner best steps",
        "input_sha256": {str(path): _sha256(path) for path in input_paths},
        "analysis_script_sha256": _sha256(Path(__file__).resolve()),
    }
    atomic_write_json(out_dir / "validation.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "input_sha256"}, indent=2))


if __name__ == "__main__":
    main()

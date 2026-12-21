"""Validate and compare Stage B3 pretrained versus random downstream initialization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from eeg_slm.eval.nested_deep import atomic_write_json

METRICS = ("accuracy", "balanced_accuracy", "auc")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-run", type=Path, required=True)
    parser.add_argument("--pretrained-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allow-smoke", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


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


def _close(actual: object, expected: object) -> bool:
    return math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12)


def _initialization(metadata: dict[str, Any]) -> str:
    if "initialization" in metadata:
        return str(metadata["initialization"])
    training = metadata["model_details"]["supervised_jepa"]["training"]
    if training == "end_to_end_from_random_initialization":
        return "random"
    raise ValueError("Cannot establish run initialization from legacy metadata.")


def _load_run(path: Path, expected_initialization: str) -> dict[str, Any]:
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError(f"Incomplete run: {path}")
    if metadata.get("architectures") != ["supervised_jepa"]:
        raise ValueError(f"Stage B3 requires only supervised_jepa: {path}")
    initialization = _initialization(metadata)
    if initialization != expected_initialization:
        raise ValueError(f"Unexpected initialization for {path}: {initialization}")
    reference = metadata.get("reference_checkpoint")
    if not reference:
        raise ValueError(f"Missing reference-checkpoint provenance: {path}")
    expected_loaded = initialization == "pretrained"
    if reference.get("weights_loaded_into_supervised_model") is not expected_loaded:
        raise ValueError(f"Checkpoint-loading metadata contradicts initialization: {path}")
    expected_training = (
        "end_to_end_from_pretrained_encoder_initialization"
        if expected_loaded
        else "end_to_end_from_random_initialization"
    )
    if metadata["model_details"]["supervised_jepa"]["training"] != expected_training:
        raise ValueError(f"Model-training metadata contradicts initialization: {path}")
    if expected_loaded:
        if reference.get("n_loaded_encoder_tensors") != 19:
            raise ValueError("Pretrained run did not record all 19 encoder tensors/buffers.")
        if not metadata["model_details"]["supervised_jepa"].get("all_parameters_trainable"):
            raise ValueError("Pretrained fine-tuning must leave all parameters trainable.")

    run = {
        "path": path,
        "metadata": metadata,
        "initialization": initialization,
        "outer": _read_csv(path / "outer_folds.csv"),
        "inner_scores": _read_csv(path / "inner_scores.csv"),
        "inner_runs": _read_csv(path / "inner_training_runs.csv"),
        "predictions": _read_csv(path / "predictions.csv"),
        "summary": _read_csv(path / "summary.csv"),
        "assignments": json.loads((path / "inner_fold_assignments.json").read_text()),
    }
    for name in ("outer", "inner_scores", "inner_runs", "predictions", "summary"):
        for row in run[name]:
            if row["architecture"] != "supervised_jepa":
                raise ValueError(f"Unexpected architecture in {name}: {path}")
            if "initialization" in row and row["initialization"] != initialization:
                raise ValueError(f"Row initialization mismatch in {name}: {path}")
    _validate_snapshot_hashes(run)
    return run


def _validate_snapshot_hashes(run: dict[str, Any]) -> None:
    metadata = run["metadata"]
    for relative, expected in metadata["code_sha256"].items():
        if relative == metadata["config_path"] or Path(relative).is_absolute():
            snapshot = run["path"] / "code_snapshot/configs" / Path(relative).name
        else:
            snapshot = run["path"] / "code_snapshot" / relative
        if not snapshot.is_file() or _sha256(snapshot) != expected:
            raise ValueError(f"Missing or modified source snapshot: {snapshot}")


def _data_signature(metadata: dict[str, Any]) -> list[tuple[Any, ...]]:
    return sorted(
        (
            Path(row["path"]).parent.name,
            Path(row["path"]).name,
            int(row["bytes"]),
            row["sha256"],
        )
        for row in metadata["data_files"]
    )


def _validate_protocol_identity(random: dict[str, Any], pretrained: dict[str, Any], smoke: bool) -> None:
    left = random["metadata"]
    right = pretrained["metadata"]
    if left["subjects"] != list(range(1, 21)) and not smoke:
        raise ValueError("Full Stage B3 analysis requires subjects 1-20 or --allow-smoke.")
    equality_keys = (
        "subjects",
        "tasks",
        "protocol",
        "protocol_config",
        "training_config",
        "effective_warmup_steps",
        "architecture_config",
        "preprocessing",
        "task_datasets",
        "device",
        "python",
        "torch_version",
        "numpy_version",
        "sklearn_version",
        "mne_version",
        "hardware",
    )
    mismatches = [key for key in equality_keys if left.get(key) != right.get(key)]
    if mismatches:
        raise ValueError(f"Random/pretrained protocol identity mismatch: {mismatches}")
    if random["assignments"] != pretrained["assignments"]:
        raise ValueError("Random/pretrained inner assignments differ.")
    if _data_signature(left) != _data_signature(right):
        raise ValueError("Random/pretrained EDF identities differ.")
    for key in ("sha256", "encoder_config"):
        if left["reference_checkpoint"][key] != right["reference_checkpoint"][key]:
            raise ValueError(f"Reference checkpoint {key} differs between initialization arms.")
    left_sources = {key: value for key, value in left["code_sha256"].items() if key.startswith("src/")}
    right_sources = {key: value for key, value in right["code_sha256"].items() if key.startswith("src/")}
    if left_sources != right_sources:
        raise ValueError("Scientific source hashes differ between initialization arms.")
    left_config = left["code_sha256"][left["config_path"]]
    right_config = right["code_sha256"][right["config_path"]]
    if left_config != right_config:
        raise ValueError("The frozen YAML configuration differs between initialization arms.")


def _validate_traces(run: dict[str, Any]) -> None:
    metadata = run["metadata"]
    subjects = [int(value) for value in metadata["subjects"]]
    tasks = metadata["tasks"]
    cfg = metadata["training_config"]
    seeds = [int(value) for value in cfg["final_seeds"]]
    rates = sorted(float(value) for value in cfg["learning_rates"])
    expected = {
        "outer": len(tasks) * len(subjects) * len(seeds),
        "inner_scores": len(tasks) * len(subjects) * (len(subjects) - 1) * len(rates),
        "inner_runs": len(tasks) * len(subjects) * int(cfg["inner_splits"]) * len(rates),
    }
    for name, count in expected.items():
        if len(run[name]) != count:
            raise ValueError(f"Unexpected {name} count: {len(run[name])} != {count}")
    if len(run["predictions"]) != metadata["n_prediction_rows"]:
        raise ValueError("Prediction count differs from metadata.")

    outer_by_key = {}
    for row in run["outer"]:
        key = (row["task"], int(row["test_subject"]), int(row["final_seed"]))
        if key in outer_by_key:
            raise ValueError(f"Duplicate outer row: {key}")
        outer_by_key[key] = row
    expected_outer = {(task, subject, seed) for task in tasks for subject in subjects for seed in seeds}
    if set(outer_by_key) != expected_outer:
        raise ValueError("Outer rows do not cover exactly every task/subject/seed.")

    predictions_by_key: dict[tuple[str, int, int], list[dict[str, str]]] = {}
    seen_predictions = set()
    for row in run["predictions"]:
        group = (row["task"], int(row["test_subject"]), int(row["final_seed"]))
        identity = (*group, int(row["sample_index"]))
        if identity in seen_predictions:
            raise ValueError(f"Duplicate prediction: {identity}")
        seen_predictions.add(identity)
        predictions_by_key.setdefault(group, []).append(row)
    for key, fold in outer_by_key.items():
        rows = sorted(predictions_by_key.get(key, []), key=lambda row: int(row["sample_index"]))
        if not rows:
            raise ValueError(f"Missing predictions for {key}")
        truth = np.asarray([int(row["y_true"]) for row in rows])
        pred = np.asarray([int(row["y_pred"]) for row in rows])
        score = np.asarray([float(row["y_score"]) for row in rows])
        if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
            raise ValueError(f"Invalid prediction probabilities for {key}")
        recomputed = {
            "accuracy": accuracy_score(truth, pred),
            "balanced_accuracy": balanced_accuracy_score(truth, pred),
            "auc": roc_auc_score(truth, score),
        }
        for metric, value in recomputed.items():
            if not _close(fold[metric], value):
                raise ValueError(f"Outer {metric} does not recompute for {key}")

    run_keys = set()
    for row in run["inner_runs"]:
        key = (row["task"], int(row["outer_subject"]), int(row["inner_fold"]), float(row["learning_rate"]))
        if key in run_keys:
            raise ValueError(f"Duplicate inner run: {key}")
        run_keys.add(key)
    score_keys = set()
    scores: dict[tuple[str, int, float], list[float]] = {}
    for row in run["inner_scores"]:
        key = (
            row["task"],
            int(row["outer_subject"]),
            int(row["inner_fold"]),
            int(row["inner_subject"]),
            float(row["learning_rate"]),
        )
        if key in score_keys:
            raise ValueError(f"Duplicate inner score: {key}")
        score_keys.add(key)
        scores.setdefault((row["task"], key[1], key[-1]), []).append(float(row["score"]))

    for task in tasks:
        for outer in subjects:
            aggregates = {
                rate: (float(np.mean(scores[(task, outer, rate)])), float(np.std(scores[(task, outer, rate)], ddof=1)))
                for rate in rates
            }
            if any(len(scores[(task, outer, rate)]) != len(subjects) - 1 for rate in rates):
                raise ValueError(f"Incomplete inner-subject scores for {task}, outer {outer}")
            best = max(mean for mean, _ in aggregates.values())
            selected = next(
                rate for rate, (mean, _) in sorted(aggregates.items())
                if math.isclose(mean, best, rel_tol=0, abs_tol=1e-12)
            )
            folds = [outer_by_key[(task, outer, seed)] for seed in seeds]
            for fold in folds:
                if not _close(fold["selected_learning_rate"], selected):
                    raise ValueError(f"Learning-rate selection mismatch for {task}, outer {outer}")
                if not _close(fold["inner_score_mean"], aggregates[selected][0]) or not _close(
                    fold["inner_score_std"], aggregates[selected][1]
                ):
                    raise ValueError(f"Inner aggregate mismatch for {task}, outer {outer}")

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
        raise ValueError("Summary rows are missing or duplicated.")
    for task in tasks:
        for seed in seeds:
            values = [outer_by_key[(task, subject, seed)] for subject in subjects]
            row = next(row for row in run["summary"] if row["task"] == task and row["summary_level"] == "seed_specific" and int(row["final_seed"]) == seed)
            _validate_summary_row(row, values)
        values = []
        for subject in subjects:
            folds = [outer_by_key[(task, subject, seed)] for seed in seeds]
            values.append({metric: float(np.mean([float(row[metric]) for row in folds])) for metric in METRICS})
        row = next(row for row in run["summary"] if row["task"] == task and row["summary_level"] == "seed_averaged_subject")
        _validate_summary_row(row, values)


def _validate_summary_row(row: dict[str, str], values: list[dict[str, Any]]) -> None:
    if int(row["n_subjects"]) != len(values):
        raise ValueError("Summary subject count mismatch.")
    for metric in METRICS:
        array = np.asarray([float(row[metric]) for row in values], dtype=np.float64)
        if not _close(row[f"mean_{metric}"], array.mean()) or not _close(row[f"std_{metric}"], array.std(ddof=1)):
            raise ValueError(f"Summary {metric} mismatch for {row['task']}.")


def _seed_averaged(run: dict[str, Any], task: str, subject: int) -> dict[str, float]:
    seeds = [int(value) for value in run["metadata"]["training_config"]["final_seeds"]]
    rows = [
        row for row in run["outer"]
        if row["task"] == task and int(row["test_subject"]) == subject
    ]
    if len(rows) != len(seeds) or {int(row["final_seed"]) for row in rows} != set(seeds):
        raise ValueError(f"Missing final seeds for {task}, subject {subject}.")
    return {metric: float(np.mean([float(row[metric]) for row in rows])) for metric in METRICS}


def _validate_prediction_identity(random: dict[str, Any], pretrained: dict[str, Any]) -> None:
    def identities(run: dict[str, Any]) -> dict[tuple[Any, ...], int]:
        return {
            (
                row["task"],
                int(row["test_subject"]),
                int(row["final_seed"]),
                int(row["sample_index"]),
            ): int(row["y_true"])
            for row in run["predictions"]
        }
    if identities(random) != identities(pretrained):
        raise ValueError("Random/pretrained prediction sample or label identities differ.")


def main() -> None:
    args = parse_args()
    random = _load_run(args.random_run.resolve(), "random")
    pretrained = _load_run(args.pretrained_run.resolve(), "pretrained")
    _validate_protocol_identity(random, pretrained, args.allow_smoke)
    _validate_traces(random)
    _validate_traces(pretrained)
    _validate_prediction_identity(random, pretrained)

    subjects = [int(value) for value in random["metadata"]["subjects"]]
    tasks = random["metadata"]["tasks"]
    seeds = random["metadata"]["training_config"]["final_seeds"]
    subject_rows = []
    method_rows = []
    comparison_rows = []
    for task in tasks:
        task_values = {"random": [], "pretrained": []}
        for subject in subjects:
            values = {
                name: _seed_averaged(run, task, subject)
                for name, run in (("random", random), ("pretrained", pretrained))
            }
            for name in task_values:
                task_values[name].append(values[name])
            row: dict[str, Any] = {"task": task, "test_subject": subject}
            for metric in METRICS:
                row[f"random_{metric}"] = values["random"][metric]
                row[f"pretrained_{metric}"] = values["pretrained"][metric]
                row[f"delta_pretrained_minus_random_{metric}"] = values["pretrained"][metric] - values["random"][metric]
            subject_rows.append(row)
        for name, values in task_values.items():
            method_row: dict[str, Any] = {
                "task": task,
                "initialization": name,
                "n_subjects": len(subjects),
                "n_final_seeds": len(seeds),
                "aggregation": "Mean within subject over final seeds, then subject summaries",
            }
            for metric in METRICS:
                array = np.asarray([value[metric] for value in values], dtype=np.float64)
                method_row[f"mean_{metric}"] = float(array.mean())
                method_row[f"std_{metric}"] = float(array.std(ddof=1))
            method_rows.append(method_row)
        deltas = np.asarray([row["delta_pretrained_minus_random_auc"] for row in subject_rows if row["task"] == task])
        comparison_rows.append(
            {
                "task": task,
                "contrast": "pretrained_minus_random",
                "n_subjects": len(subjects),
                "mean_random_auc": float(np.mean([row["random_auc"] for row in subject_rows if row["task"] == task])),
                "mean_pretrained_auc": float(np.mean([row["pretrained_auc"] for row in subject_rows if row["task"] == task])),
                "mean_delta_auc": float(deltas.mean()),
                "sd_delta_auc": float(deltas.std(ddof=1)),
                "median_delta_auc": float(np.median(deltas)),
                "min_delta_auc": float(deltas.min()),
                "max_delta_auc": float(deltas.max()),
                "n_subjects_pretrained_auc_higher": int(np.count_nonzero(deltas > 0)),
                "mean_delta_accuracy_pp_secondary": float(np.mean([100 * row["delta_pretrained_minus_random_accuracy"] for row in subject_rows if row["task"] == task])),
                "mean_delta_balanced_accuracy_pp_secondary": float(np.mean([100 * row["delta_pretrained_minus_random_balanced_accuracy"] for row in subject_rows if row["task"] == task])),
            }
        )

    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(out_dir / "paired_subjects.csv", subject_rows)
    _write_csv(out_dir / "method_summary.csv", method_rows)
    _write_csv(out_dir / "comparison_summary.csv", comparison_rows)
    input_paths = []
    for run in (random, pretrained):
        for name in (
            "metadata.json",
            "outer_folds.csv",
            "inner_scores.csv",
            "inner_training_runs.csv",
            "predictions.csv",
            "summary.csv",
            "inner_fold_assignments.json",
        ):
            input_paths.append(run["path"] / name)
    metadata = {
        "analysis_role": "smoke_validation" if args.allow_smoke else "retrospective_stage_b3_initialization_comparison",
        "contrast": "Pretrained end-to-end initialization minus random end-to-end initialization",
        "primary_endpoint": "Subject-level AUC after averaging final seeds within subject",
        "secondary_endpoints": ["accuracy", "balanced_accuracy"],
        "inference_policy": "Retrospective descriptive analysis; no p-values or confirmatory claim.",
        "subjects": subjects,
        "tasks": tasks,
        "final_seeds": seeds,
        "pretrained_checkpoint_sha256": pretrained["metadata"]["reference_checkpoint"]["sha256"],
        "scientific_source_hashes_identical": True,
        "input_sha256": {str(path): _sha256(path) for path in input_paths},
        "analysis_script_sha256": _sha256(Path(__file__).resolve()),
    }
    atomic_write_json(out_dir / "comparison_metadata.json", metadata)
    print(f"Validated Stage B3 comparison saved to {out_dir}")


if __name__ == "__main__":
    main()

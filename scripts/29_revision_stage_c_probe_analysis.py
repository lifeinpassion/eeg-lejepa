"""Independently validate and summarize Stage C frozen common-probe runs."""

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

from eeg_slm.eval.nested_deep import atomic_write_json

METRICS = ("accuracy", "balanced_accuracy", "auc")
FULL_SUBJECTS = list(range(1, 21))
FULL_TASKS = ["left_right", "rest_vs_activity"]
FULL_RANDOM_SEEDS = [1001, 1002, 1003, 1004, 1005]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-run", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument(
        "--historical-run",
        metavar="LABEL=PATH",
        help="Immutable historical reference; validate artifacts without requiring current source hashes.",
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


def _data_signature(metadata: dict[str, Any]) -> list[tuple[Any, ...]]:
    return sorted(
        (Path(item["path"]).parent.name, Path(item["path"]).name, int(item["bytes"]), item["sha256"])
        for item in metadata["data_files"]
    )


def _model_key(row: dict[str, str]) -> tuple[str, int | None]:
    return row["model_kind"], int(row["init_seed"]) if row["init_seed"] else None


def _load_run(
    label: str, run_dir: Path, allow_smoke: bool, *, require_current_hashes: bool
) -> dict[str, Any]:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError(f"Incomplete probe run: {run_dir}")
    if not allow_smoke and metadata.get("analysis_role") == "smoke_validation":
        raise ValueError(f"Smoke run cannot enter full evidence: {run_dir}")
    subjects = [int(value) for value in metadata["subjects"]]
    tasks = list(metadata["tasks"])
    random_seeds = [int(value) for value in metadata["random_seeds"]]
    if not allow_smoke and (
        subjects != FULL_SUBJECTS or tasks != FULL_TASKS or random_seeds != FULL_RANDOM_SEEDS
    ):
        raise ValueError(f"Unexpected full probe cohort/tasks/random seeds: {label}")
    if metadata.get("feature_source") != "encoder_mean" or metadata.get("selection_metric") != "auc":
        raise ValueError(f"Probe feature/selection protocol mismatch: {label}")
    checkpoints = metadata.get("checkpoints", [])
    if len(checkpoints) != 1:
        raise ValueError(f"Probe run must contain exactly one checkpoint: {label}")
    run = {
        "label": label, "path": run_dir, "metadata": metadata,
        "outer": _rows(run_dir / "outer_folds.csv"),
        "inner": _rows(run_dir / "inner_scores.csv"),
        "predictions": _rows(run_dir / "predictions.csv"),
        "paired": _rows(run_dir / "paired_random_comparisons.csv"),
        "summary": _rows(run_dir / "summary.csv"),
        "assignments": json.loads((run_dir / "inner_fold_assignments.json").read_text()),
    }
    run["n_current_hashes_checked"] = 0
    run["n_appledouble_sidecars_ignored"] = 0
    if require_current_hashes:
        checked, ignored = _validate_current_hashes(run)
        run["n_current_hashes_checked"] = checked
        run["n_appledouble_sidecars_ignored"] = ignored
    _validate_traces(run)
    return run


def _validate_current_hashes(run: dict[str, Any]) -> tuple[int, int]:
    project_root = Path(__file__).resolve().parents[1]
    config_path = Path(run["metadata"]["config_path"])
    checked = 0
    ignored = 0
    for relative, expected in run["metadata"]["code_sha256"].items():
        # macOS AppleDouble files are resource-fork metadata, not executable source.
        if Path(relative).name.startswith("._"):
            ignored += 1
            continue
        current = config_path if relative == str(config_path) else project_root / relative
        if relative == str(config_path) and not current.is_file():
            current = project_root / "configs" / config_path.name
        if not current.is_file() or _sha256(current) != expected:
            raise ValueError(f"Current scientific source differs from {run['label']} metadata: {relative}")
        checked += 1
    return checked, ignored


def _validate_traces(run: dict[str, Any]) -> None:
    label = run["label"]
    metadata = run["metadata"]
    subjects = [int(value) for value in metadata["subjects"]]
    tasks = list(metadata["tasks"])
    random_seeds = [int(value) for value in metadata["random_seeds"]]
    c_grid = sorted(float(value) for value in metadata["probe_config"]["c_grid"])
    models = [("pretrained", None), *(("random", seed) for seed in random_seeds)]
    n_models = len(models)
    expected_outer = len(tasks) * len(subjects) * n_models
    expected_inner = expected_outer * (len(subjects) - 1) * len(c_grid)
    if len(run["outer"]) != expected_outer or len(run["inner"]) != expected_inner:
        raise ValueError(
            f"{label}: unexpected outer/inner counts {len(run['outer'])}/{len(run['inner'])}; "
            f"expected {expected_outer}/{expected_inner}"
        )
    expected_predictions = sum(
        int(metadata["task_datasets"][task]["n_epochs"]) * n_models for task in tasks
    )
    if len(run["predictions"]) != expected_predictions:
        raise ValueError(f"{label}: prediction count {len(run['predictions'])} != {expected_predictions}")
    if len(run["paired"]) != len(tasks) * len(subjects) * len(random_seeds):
        raise ValueError(f"{label}: unexpected paired-random comparison count")
    if len(run["summary"]) != len(tasks) * n_models:
        raise ValueError(f"{label}: unexpected summary count")

    outer_by_key: dict[tuple[str, str, int | None, int], dict[str, str]] = {}
    for row in run["outer"]:
        model, seed = _model_key(row)
        key = (row["task"], model, seed, int(row["test_subject"]))
        if key in outer_by_key:
            raise ValueError(f"{label}: duplicate outer row {key}")
        if row["source"] != "encoder_mean" or row["checkpoint"] != metadata["checkpoints"][0]["key"]:
            raise ValueError(f"{label}: outer checkpoint/source identity mismatch")
        outer_by_key[key] = row
    expected_keys = {
        (task, model, seed, subject)
        for task in tasks for model, seed in models for subject in subjects
    }
    if set(outer_by_key) != expected_keys:
        raise ValueError(f"{label}: outer rows do not exactly cover task/model/subject combinations")

    prediction_groups: dict[tuple[str, str, int | None, int], list[dict[str, str]]] = defaultdict(list)
    prediction_identities: dict[tuple[str, str, int | None, int], set[tuple[int, int]]] = defaultdict(set)
    for row in run["predictions"]:
        model, seed = _model_key(row)
        key = (row["task"], model, seed, int(row["test_subject"]))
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
        recomputed = {
            "accuracy": accuracy_score(truth, pred),
            "balanced_accuracy": balanced_accuracy_score(truth, pred),
            "auc": roc_auc_score(truth, score),
        }
        for metric, value in recomputed.items():
            if not _close(fold[metric], value):
                raise ValueError(f"{label}: outer {metric} does not recompute for {key}")
        if int(fold["n_test"]) != len(predictions):
            raise ValueError(f"{label}: n_test mismatch for {key}")

    grouped: dict[tuple[str, str, int | None, int, float], list[float]] = defaultdict(list)
    score_keys = set()
    for row in run["inner"]:
        model, seed = _model_key(row)
        key = (
            row["task"], model, seed, int(row["outer_subject"]), int(row["inner_fold"]),
            int(row["inner_subject"]), float(row["C"]),
        )
        if key in score_keys:
            raise ValueError(f"{label}: duplicate inner score {key}")
        score_keys.add(key)
        if row["selection_metric"] != "auc":
            raise ValueError(f"{label}: inner selection metric mismatch")
        grouped[(row["task"], model, seed, key[3], key[-1])].append(float(row["score"]))
    for key, fold in outer_by_key.items():
        task, model, seed, outer = key
        candidates = []
        for c_value in c_grid:
            values = grouped[(task, model, seed, outer, c_value)]
            if len(values) != len(subjects) - 1 or not all(np.isfinite(values)):
                raise ValueError(f"{label}: incomplete inner scores for {key}, C={c_value}")
            candidates.append((float(np.mean(values)), float(np.std(values, ddof=1)), c_value))
        best = max(mean for mean, _, _ in candidates)
        selected_mean, selected_std, selected_c = next(
            (mean, std, c_value)
            for mean, std, c_value in sorted(candidates, key=lambda item: item[2])
            if math.isclose(mean, best, rel_tol=0, abs_tol=1e-12)
        )
        if not _close(fold["selected_C"], selected_c) or not _close(
            fold["inner_score_mean"], selected_mean
        ) or not _close(fold["inner_score_std"], selected_std):
            raise ValueError(f"{label}: inner C selection mismatch for {key}")

    summary_by_key = {
        (row["task"], *_model_key(row)): row for row in run["summary"]
    }
    if len(summary_by_key) != len(run["summary"]):
        raise ValueError(f"{label}: duplicate summary rows")
    for task in tasks:
        for model, seed in models:
            row = summary_by_key[(task, model, seed)]
            values = [outer_by_key[(task, model, seed, subject)] for subject in subjects]
            if int(row["n_folds"]) != len(subjects):
                raise ValueError(f"{label}: summary fold count mismatch")
            for metric in METRICS:
                array = np.asarray([float(value[metric]) for value in values])
                if not _close(row[f"mean_{metric}"], array.mean()) or not _close(
                    row[f"std_{metric}"], array.std(ddof=1)
                ):
                    raise ValueError(f"{label}: summary {metric} mismatch for {task}/{model}/{seed}")

    paired_by_key = {}
    for row in run["paired"]:
        key = (row["task"], int(row["random_seed"]), int(row["test_subject"]))
        if key in paired_by_key:
            raise ValueError(f"{label}: duplicate paired comparison {key}")
        paired_by_key[key] = row
    for task in tasks:
        for seed in random_seeds:
            for subject in subjects:
                row = paired_by_key[(task, seed, subject)]
                pretrained = outer_by_key[(task, "pretrained", None, subject)]
                random = outer_by_key[(task, "random", seed, subject)]
                for metric in ("accuracy", "auc"):
                    if not _close(row[f"pretrained_{metric}"], pretrained[metric]) or not _close(
                        row[f"random_{metric}"], random[metric]
                    ):
                        raise ValueError(f"{label}: paired comparison inputs mismatch for {task}/{seed}/{subject}")
                if not _close(
                    row["delta_auc"], float(pretrained["auc"]) - float(random["auc"])
                ) or not _close(
                    row["delta_accuracy_pp"],
                    100 * (float(pretrained["accuracy"]) - float(random["accuracy"])),
                ):
                    raise ValueError(f"{label}: paired comparison delta mismatch for {task}/{seed}/{subject}")
    run["outer_by_key"] = outer_by_key


def _validate_cross_run_identity(reference: dict[str, Any], other: dict[str, Any]) -> None:
    left = reference["metadata"]
    right = other["metadata"]
    keys = (
        "subjects", "tasks", "random_seeds", "protocol", "protocol_config", "preprocessing",
        "probe_config", "input_normalization", "task_datasets", "feature_source", "selection_metric",
        "selection_rule",
    )
    mismatches = [key for key in keys if left.get(key) != right.get(key)]
    if mismatches:
        raise ValueError(f"Probe protocol mismatch {reference['label']} vs {other['label']}: {mismatches}")
    if reference["assignments"] != other["assignments"]:
        raise ValueError(f"Probe assignments differ: {reference['label']} vs {other['label']}")
    if _data_signature(left) != _data_signature(right):
        raise ValueError(f"Probe EDF identities differ: {reference['label']} vs {other['label']}")
    if reference["prediction_identities"] != other["prediction_identities"]:
        raise ValueError(f"Probe prediction identities differ: {reference['label']} vs {other['label']}")
    left_config = left["code_sha256"][left["config_path"]]
    right_config = right["code_sha256"][right["config_path"]]
    if left_config != right_config:
        raise ValueError(f"Probe frozen YAML differs: {reference['label']} vs {other['label']}")
    left_encoder = left["checkpoints"][0]["architecture"]["encoder"]
    right_encoder = right["checkpoints"][0]["architecture"]["encoder"]
    if left_encoder != right_encoder:
        raise ValueError(f"Encoder architectures differ: {reference['label']} vs {other['label']}")


def main() -> None:
    args = parse_args()
    if not args.probe_run and not args.historical_run:
        raise ValueError("At least one probe run is required")
    runs = []
    labels = set()
    for value, historical in [
        *((value, False) for value in args.probe_run),
        *((value, True) for value in ([args.historical_run] if args.historical_run else [])),
    ]:
        label, path = _labeled_path(value)
        if label in labels:
            raise ValueError(f"Duplicate probe-run label: {label}")
        runs.append(_load_run(
            label, path, args.allow_smoke, require_current_hashes=not historical
        ))
        labels.add(label)
    if not args.allow_smoke and (len(args.probe_run) != 6 or not args.historical_run):
        raise ValueError("Full Stage C frozen-probe analysis requires six new runs plus the historical reference")
    for run in runs[1:]:
        _validate_cross_run_identity(runs[0], run)

    subject_rows: list[dict[str, Any]] = []
    random_subject_rows: list[dict[str, Any]] = []
    run_summary_rows: list[dict[str, Any]] = []
    for run in runs:
        metadata = run["metadata"]
        subjects = [int(value) for value in metadata["subjects"]]
        tasks = list(metadata["tasks"])
        random_seeds = [int(value) for value in metadata["random_seeds"]]
        checkpoint = metadata["checkpoints"][0]
        for task in tasks:
            task_values = []
            for subject in subjects:
                pretrained = run["outer_by_key"][(task, "pretrained", None, subject)]
                random_folds = [run["outer_by_key"][(task, "random", seed, subject)] for seed in random_seeds]
                values = {metric: float(pretrained[metric]) for metric in METRICS}
                random_means = {
                    metric: float(np.mean([float(row[metric]) for row in random_folds]))
                    for metric in METRICS
                }
                task_values.append({**values, **{f"random_{k}": v for k, v in random_means.items()}})
                subject_rows.append({
                    "run_label": run["label"], "task": task, "test_subject": subject,
                    "checkpoint_sha256": checkpoint["sha256"],
                    **{f"pretrained_{metric}": values[metric] for metric in METRICS},
                    **{f"random_mean_{metric}": random_means[metric] for metric in METRICS},
                    **{
                        f"delta_pretrained_minus_random_mean_{metric}": values[metric] - random_means[metric]
                        for metric in METRICS
                    },
                })
                for seed, random in zip(random_seeds, random_folds, strict=True):
                    random_subject_rows.append({
                        "run_label": run["label"], "task": task, "test_subject": subject,
                        "random_seed": seed, "checkpoint_sha256": checkpoint["sha256"],
                        **{f"pretrained_{metric}": values[metric] for metric in METRICS},
                        **{f"random_{metric}": float(random[metric]) for metric in METRICS},
                        **{
                            f"delta_pretrained_minus_random_{metric}": values[metric] - float(random[metric])
                            for metric in METRICS
                        },
                    })
            summary = {
                "run_label": run["label"], "task": task,
                "checkpoint_sha256": checkpoint["sha256"], "n_subjects": len(subjects),
                "n_random_control_seeds": len(random_seeds),
                "aggregation": "Random-control seeds averaged within subject; subject SD is descriptive",
            }
            for metric in METRICS:
                pretrained_values = np.asarray([value[metric] for value in task_values])
                random_values = np.asarray([value[f"random_{metric}"] for value in task_values])
                deltas = pretrained_values - random_values
                summary[f"mean_pretrained_{metric}"] = float(pretrained_values.mean())
                summary[f"std_pretrained_{metric}_across_subjects"] = float(pretrained_values.std(ddof=1))
                summary[f"mean_random_{metric}"] = float(random_values.mean())
                summary[f"mean_delta_{metric}"] = float(deltas.mean())
                summary[f"sd_delta_{metric}_across_subjects"] = float(deltas.std(ddof=1))
            summary["n_subjects_pretrained_auc_higher"] = int(np.count_nonzero(
                [value["auc"] > value["random_auc"] for value in task_values]
            ))
            run_summary_rows.append(summary)

    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(out_dir / "subject_metrics.csv", subject_rows)
    _write_csv(out_dir / "random_seed_subject_effects.csv", random_subject_rows)
    _write_csv(out_dir / "run_summary.csv", run_summary_rows)
    input_paths = [
        run["path"] / name
        for run in runs
        for name in (
            "metadata.json", "outer_folds.csv", "inner_scores.csv", "predictions.csv",
            "paired_random_comparisons.csv", "summary.csv", "inner_fold_assignments.json",
        )
    ]
    report = {
        "status": "passed",
        "analysis_role": "smoke_validation" if args.allow_smoke else "retrospective_stage_c_frozen_probe_analysis",
        "primary_endpoint": "Subject-level AUC; random-control seeds are not pretraining replications",
        "statistical_unit": "subject",
        "inference_policy": "Retrospective descriptive analysis; no p-values or confirmatory claims",
        "runs": [run["label"] for run in runs], "n_runs": len(runs),
        "n_outer_metrics_recomputed": sum(len(run["outer"]) for run in runs),
        "n_inner_selections_recomputed": sum(len(run["outer"]) for run in runs),
        "n_inner_subject_scores_checked": sum(len(run["inner"]) for run in runs),
        "n_predictions_checked": sum(len(run["predictions"]) for run in runs),
        "n_paired_random_comparisons_checked": sum(len(run["paired"]) for run in runs),
        "n_current_source_or_config_hashes_checked": sum(run["n_current_hashes_checked"] for run in runs),
        "n_nonexecutable_appledouble_sidecars_ignored": sum(
            run["n_appledouble_sidecars_ignored"] for run in runs
        ),
        "prediction_identities_match_across_runs": True,
        "input_sha256": {str(path): _sha256(path) for path in input_paths},
        "analysis_script_sha256": _sha256(Path(__file__).resolve()),
    }
    atomic_write_json(out_dir / "validation.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "input_sha256"}, indent=2))


if __name__ == "__main__":
    main()

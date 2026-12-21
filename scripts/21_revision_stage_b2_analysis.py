"""Validate and descriptively compare the frozen Stage B1/B2 method family."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

DEEP_ARCHITECTURES = {"supervised_jepa", "eegnet", "shallow_convnet"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fbcsp-run", type=Path, required=True)
    parser.add_argument("--jepa-run", type=Path, required=True)
    parser.add_argument("--deep-runs", type=Path, nargs="+", required=True)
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
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_run(path: Path) -> dict[str, Any]:
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError(f"Incomplete run: {path}")
    return {
        "path": path,
        "metadata": metadata,
        "outer": _read_csv(path / "outer_folds.csv"),
        "predictions": _read_csv(path / "predictions.csv"),
        "assignments": json.loads((path / "inner_fold_assignments.json").read_text()),
    }


def _metric_summary(values: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for metric in ("accuracy", "balanced_accuracy", "auc"):
        array = np.asarray([row[metric] for row in values], dtype=np.float64)
        summary[f"mean_{metric}"] = float(array.mean())
        summary[f"std_{metric}"] = float(array.std(ddof=1))
    return summary


def _seed_averaged_deep_folds(
    outer: list[dict[str, str]], architecture: str, task: str, subject: int, seeds: list[int]
) -> dict[str, float]:
    rows = [
        row
        for row in outer
        if row["architecture"] == architecture
        and row["task"] == task
        and int(row["test_subject"]) == subject
    ]
    if len(rows) != len(seeds) or {int(row["final_seed"]) for row in rows} != set(seeds):
        raise ValueError(f"Missing/duplicate deep seeds: {architecture}, {task}, subject {subject}")
    selected = {float(row["selected_learning_rate"]) for row in rows}
    if len(selected) != 1:
        raise ValueError("Final seeds disagree on the selected learning rate.")
    return {
        metric: float(np.mean([float(row[metric]) for row in rows]))
        for metric in ("accuracy", "balanced_accuracy", "auc")
    }


def main() -> None:
    args = parse_args()
    fbcsp = _load_run(args.fbcsp_run.resolve())
    jepa = _load_run(args.jepa_run.resolve())
    deep_runs = [_load_run(path.resolve()) for path in args.deep_runs]
    reference_metadata = jepa["metadata"]
    subjects = reference_metadata["subjects"]
    tasks = reference_metadata["tasks"]
    if subjects != list(range(1, 21)) and not args.allow_smoke:
        raise ValueError("Full Stage B2 analysis requires subjects 1-20 or --allow-smoke.")
    if fbcsp["metadata"]["subjects"] != subjects or fbcsp["metadata"]["tasks"] != tasks:
        raise ValueError("FBCSP cohort/tasks differ from JEPA.")
    if fbcsp["assignments"] != jepa["assignments"]:
        raise ValueError("FBCSP and JEPA inner assignments differ.")
    if len(reference_metadata.get("checkpoints", [])) != 1:
        raise ValueError("The reference must contain exactly one pretrained JEPA checkpoint.")

    deep_outer: list[dict[str, str]] = []
    deep_predictions: list[dict[str, str]] = []
    final_seeds: list[int] | None = None
    max_steps: set[int] = set()
    architectures_seen: set[str] = set()
    for run in deep_runs:
        metadata = run["metadata"]
        if metadata["subjects"] != subjects or metadata["tasks"] != tasks:
            raise ValueError("Deep-baseline cohort/tasks differ from JEPA.")
        if run["assignments"] != jepa["assignments"]:
            raise ValueError("Deep-baseline and JEPA inner assignments differ.")
        seeds = [int(seed) for seed in metadata["training_config"]["final_seeds"]]
        if final_seeds is None:
            final_seeds = seeds
        elif seeds != final_seeds:
            raise ValueError("Deep runs use different final seed sets.")
        max_steps.add(int(metadata["training_config"]["max_steps"]))
        if architectures_seen.intersection(metadata["architectures"]):
            raise ValueError("A deep architecture is duplicated across input runs.")
        architectures_seen.update(metadata["architectures"])
        deep_outer.extend(run["outer"])
        deep_predictions.extend(run["predictions"])
    if architectures_seen != DEEP_ARCHITECTURES:
        raise ValueError(
            f"Stage B2 requires {sorted(DEEP_ARCHITECTURES)}; got {sorted(architectures_seen)}."
        )
    if len(max_steps) != 1 or final_seeds is None:
        raise ValueError("Deep runs use inconsistent optimization budgets or no final seeds.")

    fbcsp_by_key = {
        (row["task"], int(row["test_subject"])): row for row in fbcsp["outer"]
    }
    jepa_by_key = {
        (row["task"], int(row["test_subject"])): row
        for row in jepa["outer"]
        if row["model_kind"] == "pretrained"
    }
    expected_keys = {(task, subject) for task in tasks for subject in subjects}
    if set(fbcsp_by_key) != expected_keys or set(jepa_by_key) != expected_keys:
        raise ValueError("Missing or duplicate FBCSP/JEPA outer-subject rows.")

    jepa_predictions = {}
    for task, subject in expected_keys:
        rows = sorted(
            (
                row
                for row in jepa["predictions"]
                if row["task"] == task
                and row["model_kind"] == "pretrained"
                and int(row["test_subject"]) == subject
            ),
            key=lambda row: int(row["sample_index"]),
        )
        if not rows:
            raise ValueError(f"Missing JEPA predictions: {task}, subject {subject}")
        jepa_predictions[(task, subject)] = rows

    method_rows = []
    comparison_subject_rows = []
    comparison_summary_rows = []
    methods = ["fbcsp", *sorted(DEEP_ARCHITECTURES)]
    for task in tasks:
        for subject in subjects:
            key = (task, subject)
            reference_pred = jepa_predictions[key]
            fbcsp_pred = sorted(
                (
                    row
                    for row in fbcsp["predictions"]
                    if row["task"] == task and int(row["test_subject"]) == subject
                ),
                key=lambda row: int(row["sample_index"]),
            )
            if len(fbcsp_pred) != len(reference_pred):
                raise ValueError("FBCSP/JEPA prediction count mismatch.")
            for left, right in zip(fbcsp_pred, reference_pred, strict=True):
                if left["sample_index"] != right["sample_index"] or left["y_true"] != right["y_true"]:
                    raise ValueError("FBCSP/JEPA prediction identity mismatch.")

        jepa_subject_values = []
        fbcsp_subject_values = []
        deep_subject_values = {architecture: [] for architecture in sorted(DEEP_ARCHITECTURES)}
        for subject in subjects:
            key = (task, subject)
            jepa_fold = jepa_by_key[key]
            jepa_values = {
                metric: float(jepa_fold[metric])
                for metric in ("accuracy", "balanced_accuracy", "auc")
            }
            jepa_subject_values.append(jepa_values)
            fbcsp_fold = fbcsp_by_key[key]
            fbcsp_values = {
                metric: float(fbcsp_fold[metric])
                for metric in ("accuracy", "balanced_accuracy", "auc")
            }
            fbcsp_subject_values.append(fbcsp_values)
            for architecture in sorted(DEEP_ARCHITECTURES):
                values = _seed_averaged_deep_folds(
                    deep_outer, architecture, task, subject, final_seeds
                )
                deep_subject_values[architecture].append(values)
                for seed in final_seeds:
                    deep_pred = sorted(
                        (
                            row
                            for row in deep_predictions
                            if row["task"] == task
                            and row["architecture"] == architecture
                            and int(row["test_subject"]) == subject
                            and int(row["final_seed"]) == seed
                        ),
                        key=lambda row: int(row["sample_index"]),
                    )
                    reference_pred = jepa_predictions[key]
                    if len(deep_pred) != len(reference_pred):
                        raise ValueError("Deep/JEPA prediction count mismatch.")
                    for left, right in zip(deep_pred, reference_pred, strict=True):
                        if left["sample_index"] != right["sample_index"] or left["y_true"] != right["y_true"]:
                            raise ValueError("Deep/JEPA prediction identity mismatch.")

            for baseline, baseline_values in [
                ("fbcsp", fbcsp_values),
                *[
                    (architecture, deep_subject_values[architecture][-1])
                    for architecture in sorted(DEEP_ARCHITECTURES)
                ],
            ]:
                comparison_subject_rows.append(
                    {
                        "task": task,
                        "test_subject": subject,
                        "baseline": baseline,
                        "baseline_auc": baseline_values["auc"],
                        "jepa_auc": jepa_values["auc"],
                        "delta_jepa_minus_baseline_auc": jepa_values["auc"] - baseline_values["auc"],
                        "baseline_accuracy": baseline_values["accuracy"],
                        "jepa_accuracy": jepa_values["accuracy"],
                        "delta_jepa_minus_baseline_accuracy_pp": 100
                        * (jepa_values["accuracy"] - baseline_values["accuracy"]),
                    }
                )

        all_method_values = {
            "jepa_frozen": jepa_subject_values,
            "fbcsp": fbcsp_subject_values,
            **deep_subject_values,
        }
        for method, values in all_method_values.items():
            method_rows.append(
                {
                    "task": task,
                    "method": method,
                    "n_subjects": len(values),
                    "n_final_seeds": len(final_seeds) if method in DEEP_ARCHITECTURES else 1,
                    "aggregation": (
                        "Mean within subject over final seeds, then subject summaries"
                        if method in DEEP_ARCHITECTURES
                        else "Single fixed model, subject summaries"
                    ),
                    **_metric_summary(values),
                }
            )

        for baseline in methods:
            rows = [
                row
                for row in comparison_subject_rows
                if row["task"] == task and row["baseline"] == baseline
            ]
            deltas = np.asarray(
                [row["delta_jepa_minus_baseline_auc"] for row in rows], dtype=np.float64
            )
            comparison_summary_rows.append(
                {
                    "task": task,
                    "baseline": baseline,
                    "n_subjects": len(rows),
                    "mean_baseline_auc": float(np.mean([row["baseline_auc"] for row in rows])),
                    "mean_jepa_auc": float(np.mean([row["jepa_auc"] for row in rows])),
                    "mean_delta_jepa_minus_baseline_auc": float(deltas.mean()),
                    "sd_delta_auc": float(deltas.std(ddof=1)),
                    "median_delta_auc": float(np.median(deltas)),
                    "min_delta_auc": float(deltas.min()),
                    "max_delta_auc": float(deltas.max()),
                    "n_subjects_jepa_auc_higher": int(np.count_nonzero(deltas > 0)),
                    "mean_delta_accuracy_pp_secondary": float(
                        np.mean([row["delta_jepa_minus_baseline_accuracy_pp"] for row in rows])
                    ),
                }
            )

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(out_dir / "method_summary.csv", method_rows)
    _write_csv(out_dir / "comparison_subjects.csv", comparison_subject_rows)
    _write_csv(out_dir / "comparison_summary.csv", comparison_summary_rows)
    input_paths = []
    for run in [fbcsp, jepa, *deep_runs]:
        for name in (
            "metadata.json",
            "outer_folds.csv",
            "predictions.csv",
            "inner_fold_assignments.json",
        ):
            input_paths.append(run["path"] / name)
    metadata = {
        "analysis_role": "smoke_validation" if args.allow_smoke else "retrospective_stage_b2_comparison",
        "comparison": "Frozen JEPA encoder_mean minus each baseline under identical subject folds",
        "deep_aggregation": "Average final-seed metrics within subject before cross-subject summaries",
        "statistical_unit": "subject",
        "inference_policy": "Descriptive only; no p-values or best-method selection.",
        "subjects": subjects,
        "tasks": tasks,
        "deep_architectures": sorted(DEEP_ARCHITECTURES),
        "deep_final_seeds": final_seeds,
        "deep_max_steps": next(iter(max_steps)),
        "jepa_checkpoint_sha256": reference_metadata["checkpoints"][0]["sha256"],
        "input_sha256": {str(path): _sha256(path) for path in input_paths},
        "analysis_script_sha256": _sha256(Path(__file__).resolve()),
    }
    (out_dir / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

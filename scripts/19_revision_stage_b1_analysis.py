"""Validate and descriptively compare matched Stage B1 FBCSP/JEPA runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fbcsp-run", type=Path, required=True)
    parser.add_argument("--jepa-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-smoke",
        action="store_true",
        help="Permit a reduced-cohort mechanical check; outputs remain smoke-only.",
    )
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
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_run(path: Path) -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError(f"Incomplete run: {path}")
    outer = _read_csv(path / "outer_folds.csv")
    predictions = _read_csv(path / "predictions.csv")
    assignments = json.loads((path / "inner_fold_assignments.json").read_text())
    return metadata, outer, predictions, assignments


def main() -> None:
    args = parse_args()
    fbcsp_dir = args.fbcsp_run.resolve()
    jepa_dir = args.jepa_run.resolve()
    fbcsp_meta, fbcsp_outer, fbcsp_pred, fbcsp_assignments = _load_run(fbcsp_dir)
    jepa_meta, jepa_outer, jepa_pred, jepa_assignments = _load_run(jepa_dir)
    if fbcsp_meta["subjects"] != jepa_meta["subjects"]:
        raise ValueError("FBCSP and JEPA cohorts differ.")
    if fbcsp_meta["tasks"] != jepa_meta["tasks"]:
        raise ValueError("FBCSP and JEPA task sets differ.")
    if fbcsp_meta["protocol_config"] != jepa_meta["protocol_config"]:
        # Random seeds and feature source are irrelevant to the fold-plan comparison,
        # so compare the actual shared fields explicitly below instead of accepting drift.
        shared = ("inner_splits", "split_seed", "selection_metric", "rest_balance_seed")
        for key in shared:
            if fbcsp_meta["protocol_config"][key] != jepa_meta["protocol_config"][key]:
                raise ValueError(f"Common protocol mismatch: {key}")
    if fbcsp_assignments != jepa_assignments:
        raise ValueError("FBCSP and JEPA inner-fold assignments differ.")
    subjects = fbcsp_meta["subjects"]
    tasks = fbcsp_meta["tasks"]
    if subjects != list(range(1, 21)) and not args.allow_smoke:
        raise ValueError("Full Stage B1 analysis requires subjects 1-20 or explicit --allow-smoke.")
    if len(jepa_meta.get("checkpoints", [])) != 1:
        raise ValueError("Stage B1 requires exactly one JEPA checkpoint.")

    fbcsp_by_key = {
        (row["task"], int(row["test_subject"])): row for row in fbcsp_outer
    }
    jepa_by_key = {
        (row["task"], int(row["test_subject"])): row
        for row in jepa_outer
        if row["model_kind"] == "pretrained"
    }
    expected_keys = {(task, subject) for task in tasks for subject in subjects}
    if set(fbcsp_by_key) != expected_keys or set(jepa_by_key) != expected_keys:
        raise ValueError("Missing or duplicate FBCSP/JEPA outer-subject rows.")

    fbcsp_pred_by_key = {}
    jepa_pred_by_key = {}
    for task, subject in expected_keys:
        fbcsp_pred_by_key[(task, subject)] = [
            row for row in fbcsp_pred if row["task"] == task and int(row["test_subject"]) == subject
        ]
        jepa_pred_by_key[(task, subject)] = [
            row
            for row in jepa_pred
            if row["task"] == task
            and row["model_kind"] == "pretrained"
            and int(row["test_subject"]) == subject
        ]

    subject_rows = []
    for task, subject in sorted(expected_keys):
        fbcsp_fold = fbcsp_by_key[(task, subject)]
        jepa_fold = jepa_by_key[(task, subject)]
        fbcsp_rows = sorted(fbcsp_pred_by_key[(task, subject)], key=lambda row: int(row["sample_index"]))
        jepa_rows = sorted(jepa_pred_by_key[(task, subject)], key=lambda row: int(row["sample_index"]))
        if len(fbcsp_rows) != len(jepa_rows) or not fbcsp_rows:
            raise ValueError(f"Prediction count mismatch: {task}, subject {subject}")
        for fbcsp_row, jepa_row in zip(fbcsp_rows, jepa_rows, strict=True):
            if fbcsp_row["sample_index"] != jepa_row["sample_index"] or fbcsp_row["y_true"] != jepa_row["y_true"]:
                raise ValueError(f"Prediction identity mismatch: {task}, subject {subject}")
        fbcsp_auc = float(fbcsp_fold["auc"])
        jepa_auc = float(jepa_fold["auc"])
        fbcsp_accuracy = float(fbcsp_fold["accuracy"])
        jepa_accuracy = float(jepa_fold["accuracy"])
        subject_rows.append(
            {
                "task": task,
                "test_subject": subject,
                "fbcsp_auc": fbcsp_auc,
                "jepa_auc": jepa_auc,
                "delta_jepa_minus_fbcsp_auc": jepa_auc - fbcsp_auc,
                "fbcsp_accuracy": fbcsp_accuracy,
                "jepa_accuracy": jepa_accuracy,
                "delta_jepa_minus_fbcsp_accuracy_pp": 100 * (jepa_accuracy - fbcsp_accuracy),
            }
        )

    summary_rows = []
    for task in tasks:
        rows = [row for row in subject_rows if row["task"] == task]
        deltas = np.asarray([row["delta_jepa_minus_fbcsp_auc"] for row in rows])
        summary_rows.append(
            {
                "task": task,
                "n_subjects": len(rows),
                "mean_fbcsp_auc": float(np.mean([row["fbcsp_auc"] for row in rows])),
                "mean_jepa_auc": float(np.mean([row["jepa_auc"] for row in rows])),
                "mean_delta_jepa_minus_fbcsp_auc": float(deltas.mean()),
                "sd_delta_auc": float(deltas.std(ddof=1)),
                "median_delta_auc": float(np.median(deltas)),
                "min_delta_auc": float(deltas.min()),
                "max_delta_auc": float(deltas.max()),
                "n_subjects_jepa_auc_higher": int(np.count_nonzero(deltas > 0)),
                "mean_delta_accuracy_pp_secondary": float(
                    np.mean([row["delta_jepa_minus_fbcsp_accuracy_pp"] for row in rows])
                ),
            }
        )

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(out_dir / "comparison_subjects.csv", subject_rows)
    _write_csv(out_dir / "comparison_summary.csv", summary_rows)
    input_paths = [
        fbcsp_dir / "metadata.json",
        fbcsp_dir / "outer_folds.csv",
        fbcsp_dir / "predictions.csv",
        fbcsp_dir / "inner_fold_assignments.json",
        jepa_dir / "metadata.json",
        jepa_dir / "outer_folds.csv",
        jepa_dir / "predictions.csv",
        jepa_dir / "inner_fold_assignments.json",
    ]
    metadata = {
        "analysis_role": "smoke_validation" if args.allow_smoke else "retrospective_stage_b1_comparison",
        "comparison": "JEPA encoder_mean minus FBCSP under identical outer/inner subject folds",
        "statistical_unit": "subject",
        "inference_policy": "Descriptive only; no p-values or best-protocol selection.",
        "subjects": subjects,
        "tasks": tasks,
        "jepa_checkpoint_sha256": jepa_meta["checkpoints"][0]["sha256"],
        "input_sha256": {str(path): _sha256(path) for path in input_paths},
        "analysis_script_sha256": _sha256(Path(__file__).resolve()),
    }
    (out_dir / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

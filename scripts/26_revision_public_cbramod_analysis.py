"""Independently validate the full Stage C4 public CBraMod artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from eeg_slm.eval.nested_deep import atomic_write_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--common-run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _close(left: Any, right: Any) -> bool:
    return bool(np.isclose(float(left), float(right), rtol=0, atol=1e-12))


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    common_dir = args.common_run_dir.resolve()
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("The public CBraMod run is not complete.")
    if metadata["analysis_role"] != "retrospective_stage_c4_public_cbramod":
        raise ValueError("Smoke or unexpected analysis roles cannot enter full evidence.")
    if metadata["subjects"] != list(range(1, 21)) or metadata["tasks"] != [
        "left_right",
        "rest_vs_activity",
    ]:
        raise ValueError("Unexpected Stage C4 cohort or tasks.")

    current_hash_failures = []
    snapshot_hash_failures = []
    config_path = Path(metadata["config_path"])
    for relative, expected in metadata["code_sha256"].items():
        current = config_path if relative == str(config_path) else PROJECT_ROOT / relative
        snapshot = (
            run_dir / "code_snapshot" / "configs" / config_path.name
            if relative == str(config_path)
            else run_dir / "code_snapshot" / relative
        )
        if not current.is_file() or _sha256(current) != expected:
            current_hash_failures.append(relative)
        if not snapshot.is_file() or _sha256(snapshot) != expected:
            snapshot_hash_failures.append(relative)
    if current_hash_failures or snapshot_hash_failures:
        raise ValueError(
            f"Code hash failures: current={current_hash_failures}, snapshot={snapshot_hash_failures}"
        )
    data_hash_failures = []
    for item in metadata["data_files"]:
        path = Path(item["path"])
        if not path.is_file() or path.stat().st_size != item["bytes"] or _sha256(path) != item["sha256"]:
            data_hash_failures.append(str(path))
    if data_hash_failures:
        raise ValueError(f"Raw-data hash failures: {data_hash_failures}")
    checkpoint = Path(metadata["public_model"]["checkpoint_path"])
    if _sha256(checkpoint) != metadata["public_model"]["checkpoint_sha256"]:
        raise ValueError("Public checkpoint hash mismatch.")

    assignments = json.loads((run_dir / "inner_fold_assignments.json").read_text())
    common_assignments = json.loads((common_dir / "inner_fold_assignments.json").read_text())
    if assignments != common_assignments:
        raise ValueError("Stage C4 and common-protocol inner assignments differ.")
    predictions = _rows(run_dir / "predictions.csv")
    common_predictions = [
        row for row in _rows(common_dir / "predictions.csv") if row["model_kind"] == "pretrained"
    ]
    def key(row: dict[str, str]) -> tuple[str, int]:
        return row["task"], int(row["sample_index"])

    predictions = sorted(predictions, key=key)
    common_predictions = sorted(common_predictions, key=key)
    if len(predictions) != len(common_predictions) or len(predictions) != 2700:
        raise ValueError("Unexpected prediction count.")
    for public, common in zip(predictions, common_predictions, strict=True):
        if key(public) != key(common):
            raise ValueError("Prediction sample identities differ from the common protocol.")
        if int(public["test_subject"]) != int(common["test_subject"]) or int(
            public["y_true"]
        ) != int(common["y_true"]):
            raise ValueError("Prediction subject/label identities differ from the common protocol.")

    outer = _rows(run_dir / "outer_folds.csv")
    inner = _rows(run_dir / "inner_scores.csv")
    summaries = _rows(run_dir / "summary.csv")
    if len(outer) != 40 or len(inner) != 8360 or len(summaries) != 2:
        raise ValueError(
            f"Unexpected result counts: outer={len(outer)}, inner={len(inner)}, summaries={len(summaries)}"
        )
    for task in metadata["tasks"]:
        task_dir = run_dir / f"task_{task}"
        features = np.load(task_dir / "features.npy", allow_pickle=False)
        task_predictions = [row for row in predictions if row["task"] == task]
        if features.shape != (len(task_predictions), 200) or not np.isfinite(features).all():
            raise ValueError(f"Invalid full feature matrix for {task}.")
        task_summary = json.loads((task_dir / "summary.json").read_text())
        if _sha256(task_dir / "features.npy") != task_summary["features_sha256"]:
            raise ValueError(f"Feature hash mismatch for {task}.")

    for fold in outer:
        selected = [
            row
            for row in predictions
            if row["task"] == fold["task"]
            and int(row["test_subject"]) == int(fold["test_subject"])
        ]
        truth = np.asarray([int(row["y_true"]) for row in selected])
        prediction = np.asarray([int(row["y_pred"]) for row in selected])
        score = np.asarray([float(row["y_score"]) for row in selected])
        expected = {
            "accuracy": accuracy_score(truth, prediction),
            "balanced_accuracy": balanced_accuracy_score(truth, prediction),
            "auc": roc_auc_score(truth, score),
        }
        for metric, value in expected.items():
            if not _close(fold[metric], value):
                raise ValueError(
                    f"Outer metric mismatch: {fold['task']} subject {fold['test_subject']} {metric}."
                )

    grouped: dict[tuple[str, int, float], list[float]] = defaultdict(list)
    for row in inner:
        grouped[(row["task"], int(row["outer_subject"]), float(row["C"]))].append(
            float(row["score"])
        )
    if len(grouped) != 2 * 20 * 11 or any(len(values) != 19 for values in grouped.values()):
        raise ValueError("Each task/outer/C inner aggregate must contain exactly 19 subjects.")
    for fold in outer:
        candidates = [
            (float(np.mean(values)), float(np.std(values, ddof=1)), c)
            for (task, subject, c), values in grouped.items()
            if task == fold["task"] and subject == int(fold["test_subject"])
        ]
        best = max(mean for mean, _, _ in candidates)
        selected_mean, selected_std, selected_c = next(
            (mean, std, c)
            for mean, std, c in sorted(candidates, key=lambda item: item[2])
            if np.isclose(mean, best, rtol=0, atol=1e-12)
        )
        if not _close(fold["selected_C"], selected_c) or not _close(
            fold["inner_score_mean"], selected_mean
        ) or not _close(fold["inner_score_std"], selected_std):
            raise ValueError(
                f"Inner selection mismatch: {fold['task']} subject {fold['test_subject']}."
            )

    validated_summaries = []
    for summary in summaries:
        folds = [row for row in outer if row["task"] == summary["task"]]
        validated = {"task": summary["task"], "model": "cbramod_public_pretrained"}
        for metric in ("accuracy", "balanced_accuracy", "auc"):
            values = np.asarray([float(row[metric]) for row in folds])
            mean_key = f"mean_{metric}"
            std_key = f"std_{metric}"
            validated[mean_key] = float(values.mean())
            validated[std_key] = float(values.std(ddof=1))
            if not _close(summary[mean_key], validated[mean_key]) or not _close(
                summary[std_key], validated[std_key]
            ):
                raise ValueError(f"Summary mismatch: {summary['task']} {metric}.")
        validated_summaries.append(validated)
    _write_csv(out_dir / "validated_summary.csv", validated_summaries)
    report = {
        "status": "passed",
        "run_dir": str(run_dir),
        "common_run_dir": str(common_dir),
        "analysis_script": str(Path(__file__).resolve()),
        "analysis_script_sha256": _sha256(Path(__file__).resolve()),
        "outer_metrics_recomputed": len(outer),
        "inner_selections_recomputed": len(outer),
        "inner_subject_c_aggregates_checked": len(grouped),
        "inner_rows_checked": len(inner),
        "prediction_sample_label_identities_checked": len(predictions),
        "feature_matrices_checked": 2,
        "code_hashes_checked": len(metadata["code_sha256"]),
        "snapshot_hashes_checked": len(metadata["code_sha256"]),
        "raw_data_hashes_checked": len(metadata["data_files"]),
        "checkpoint_sha256": metadata["public_model"]["checkpoint_sha256"],
        "assignments_match_common_protocol": True,
        "summaries": validated_summaries,
        "scope": (
            "Retrospective external-corpus public-pretrained comparator; descriptive only; "
            "not compute-, architecture-, parameter-, or preprocessing-matched."
        ),
    }
    atomic_write_json(out_dir / "validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

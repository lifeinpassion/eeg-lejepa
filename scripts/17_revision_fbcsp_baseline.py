"""Run the frozen retrospective Stage B1 FBCSP baseline.

The search space is read from configs/revision_fbcsp.yaml rather than exposed as
result-adjustable command-line search arguments. The output directory must be
new or empty. Smoke outputs validate mechanics only and are not paper evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from mne.datasets import eegbci
from rich.console import Console

from eeg_slm.data import PreprocessingConfig
from eeg_slm.eval import build_motor_imagery_dataset
from eeg_slm.eval.fbcsp import FBCSPConfig, nested_fbcsp_loso
from eeg_slm.utils.seeding import set_global_seed

console = Console()
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/revision_fbcsp.yaml"
    )
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--tasks", nargs="+", choices=["left_right", "rest_vs_activity"])
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_hashes(config_path: Path) -> dict[str, str]:
    source_paths = sorted((PROJECT_ROOT / "src").rglob("*.py"))
    relative_paths = ["scripts/17_revision_fbcsp_baseline.py"] + [
        str(path.relative_to(PROJECT_ROOT)) for path in source_paths
    ]
    hashes = {path: _sha256(PROJECT_ROOT / path) for path in relative_paths}
    hashes[str(config_path.resolve())] = _sha256(config_path)
    return hashes


def _data_manifest(data_root: Path, subjects: list[int]) -> list[dict[str, Any]]:
    manifest = []
    for subject in subjects:
        resolved = eegbci.load_data(
            subjects=[subject],
            runs=[4, 8, 12],
            path=str(data_root),
            update_path=False,
        )
        for filename in resolved:
            path = Path(filename)
            if not path.is_file():
                raise FileNotFoundError(f"Required evaluation recording is missing: {path}")
            manifest.append(
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return manifest


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _record_failure(out_dir: Path, metadata: dict[str, Any], exc: BaseException) -> None:
    metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
    metadata["error"] = f"{type(exc).__name__}: {exc}"
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    raw_cfg = yaml.safe_load(config_path.read_text())
    protocol = raw_cfg["protocol"]
    subjects = args.subjects or protocol["subjects"]
    tasks = args.tasks or protocol["tasks"]
    if len(subjects) < 4 or len(set(subjects)) != len(subjects):
        raise ValueError("Stage B1 requires at least four unique subjects.")
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Tasks must be nonempty and unique.")

    fbcsp_raw = raw_cfg["fbcsp"]
    fbcsp_cfg = FBCSPConfig(
        sfreq=float(raw_cfg["preprocessing"]["resample_hz"]),
        bands_hz=tuple(tuple(map(float, band)) for band in fbcsp_raw["bands_hz"]),
        filter_order=int(fbcsp_raw["filter_order"]),
        csp_pairs=tuple(int(value) for value in fbcsp_raw["csp_pairs"]),
        csp_regularization=fbcsp_raw["csp_regularization"],
        covariance_estimation=fbcsp_raw["covariance_estimation"],
        component_order=fbcsp_raw["component_order"],
        norm_trace=bool(fbcsp_raw["norm_trace"]),
        log_power=bool(fbcsp_raw["log_power"]),
        c_grid=tuple(float(value) for value in fbcsp_raw["c_grid"]),
        class_weight=fbcsp_raw["class_weight"],
        solver=fbcsp_raw["solver"],
        max_iter=int(fbcsp_raw["max_iter"]),
        random_state=int(fbcsp_raw["random_state"]),
        inner_splits=int(protocol["inner_splits"]),
        split_seed=int(protocol["split_seed"]),
    )
    if protocol["selection_metric"] != "auc":
        raise ValueError("The frozen Stage B1 protocol requires inner AUC selection.")

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(fbcsp_cfg.random_state, deterministic=False)

    metadata: dict[str, Any] = {
        "status": "running",
        "protocol": "retrospective_outer_subject_loso_inner_grouped_3fold",
        "analysis_role": "retrospective_stage_b1_fbcsp",
        "cohort_limitation": (
            "Inner selection prevents new outer-test tuning but does not erase historical "
            "development use of subjects 1-20. No confirmatory claim is permitted."
        ),
        "comparison_policy": (
            "FBCSP results are standalone until the fixed JEPA comparator is rerun with "
            "identical inner assignments. All tasks and configurations are reported; no "
            "best-result or selective p-value policy is permitted."
        ),
        "selection_metric": "auc",
        "selection_rule": (
            "Maximum unweighted mean of per-subject inner-validation AUCs; ties select "
            "fewer CSP pairs, then smaller C."
        ),
        "reported_metrics": ["accuracy", "balanced_accuracy", "auc"],
        "summary_uncertainty": (
            "Sample standard deviation across outer test subjects (ddof=1), descriptive only."
        ),
        "statistical_unit": "subject",
        "inference_policy": "Descriptive Stage B1 outputs; no new p-values.",
        "subjects": subjects,
        "tasks": tasks,
        "config_path": str(config_path),
        "protocol_config": protocol,
        "preprocessing": raw_cfg["preprocessing"],
        "fbcsp_config": asdict(fbcsp_cfg),
        "input_normalization": (
            "No per-epoch/channel z-score for FBCSP because CSP uses spatial variance. "
            "Fixed filters act independently within each epoch; CSP and StandardScaler "
            "are fit only on the applicable training partition."
        ),
        "task_datasets": {},
        "python": sys.version,
        "numpy_version": version("numpy"),
        "scipy_version": version("scipy"),
        "sklearn_version": version("scikit-learn"),
        "mne_version": version("mne"),
        "command": sys.argv,
        "code_sha256": _code_hashes(config_path),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    outer_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    all_assignments: dict[str, Any] = {}

    try:
        pp_raw = raw_cfg["preprocessing"]
        pp = PreprocessingConfig(
            bandpass_low_hz=pp_raw["bandpass_low_hz"],
            bandpass_high_hz=pp_raw["bandpass_high_hz"],
            notch_hz=pp_raw["notch_hz"],
            reference=pp_raw["reference"],
            resample_hz=pp_raw["resample_hz"],
            epoch_length_s=pp_raw["epoch_length_s"],
            epoch_overlap_s=pp_raw["epoch_overlap_s"],
        )
        data_root = Path(raw_cfg["paths"]["data_root"])
        if not data_root.is_absolute():
            data_root = PROJECT_ROOT / data_root
        metadata["data_files"] = _data_manifest(data_root, subjects)
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

        reference_assignments = None
        for task in tasks:
            console.print(f"[bold]Loading {task} without per-channel z-scoring[/bold]")
            dataset = build_motor_imagery_dataset(
                subjects=subjects,
                data_root=data_root,
                preprocessing=pp,
                task=task,
                to_microvolts=bool(pp_raw["to_microvolts"]),
                zscore=bool(pp_raw["zscore"]),
                balance_rest=True,
                balance_seed=int(protocol["rest_balance_seed"]),
            )
            console.print(dataset.summary())
            metadata["task_datasets"][task] = {
                "n_epochs": len(dataset.y),
                "n_class_0": int(np.count_nonzero(dataset.y == 0)),
                "n_class_1": int(np.count_nonzero(dataset.y == 1)),
                "n_rest_epochs_removed": dataset.n_rest_epochs_removed,
                "rest_balance_seed": dataset.rest_balance_seed,
            }
            result = nested_fbcsp_loso(
                dataset.X,
                dataset.y,
                dataset.subject_ids,
                cfg=fbcsp_cfg,
                verbose=True,
            )
            if reference_assignments is None:
                reference_assignments = result.assignments
            elif result.assignments != reference_assignments:
                raise ValueError("Inner assignments differ across tasks.")
            all_assignments[task] = {
                str(outer): {str(subject): fold for subject, fold in mapping.items()}
                for outer, mapping in result.assignments.items()
            }
            common = {"task": task, "method": "fbcsp_ledoit_wolf_logistic"}
            outer_rows.extend({**common, **row} for row in result.folds)
            inner_rows.extend({**common, **row} for row in result.inner_scores)
            prediction_rows.extend({**common, **row} for row in result.predictions)
            summary_rows.append({**common, **result.summary()})

        _write_csv(out_dir / "outer_folds.csv", outer_rows)
        _write_csv(out_dir / "inner_scores.csv", inner_rows)
        _write_csv(out_dir / "predictions.csv", prediction_rows)
        _write_csv(out_dir / "summary.csv", summary_rows)
        (out_dir / "inner_fold_assignments.json").write_text(
            json.dumps(all_assignments, indent=2) + "\n"
        )
        metadata["status"] = "complete"
        metadata["n_outer_rows"] = len(outer_rows)
        metadata["n_inner_rows"] = len(inner_rows)
        metadata["n_prediction_rows"] = len(prediction_rows)
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        console.print(f"[green]Saved Stage B1 FBCSP evaluation to {out_dir}[/green]")
    except BaseException as exc:
        _record_failure(out_dir, metadata, exc)
        raise


if __name__ == "__main__":
    main()

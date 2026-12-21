"""Run the frozen Stage C4 public CBraMod nested linear-probe comparator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
import yaml
from mne.datasets import eegbci
from rich.console import Console

from eeg_slm.data import PreprocessingConfig
from eeg_slm.eval import build_motor_imagery_dataset
from eeg_slm.eval.grouped_probe import nested_binary_probe_grouped_loso
from eeg_slm.eval.nested_deep import atomic_write_json
from eeg_slm.eval.nested_probe import NestedProbeConfig
from eeg_slm.models.public_cbramod import (
    extract_public_cbramod_features,
    load_public_cbramod,
)
from eeg_slm.utils.seeding import get_device, set_global_seed

console = Console()
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/revision_public_cbramod.yaml"
    )
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--tasks", nargs="+", choices=["left_right", "rest_vs_activity"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "musa"], default="auto")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _code_hashes(config_path: Path) -> dict[str, str]:
    source_paths = sorted((PROJECT_ROOT / "src").rglob("*.py"))
    third_party_root = PROJECT_ROOT / "third_party" / "CBraMod"
    third_party_paths = sorted(third_party_root.rglob("*.py"))
    third_party_paths += sorted(third_party_root.rglob("LICENSE"))
    relative = ["scripts/24_revision_public_cbramod.py"] + [
        str(path.relative_to(PROJECT_ROOT)) for path in source_paths + third_party_paths
    ]
    hashes = {path: _sha256(PROJECT_ROOT / path) for path in relative}
    hashes[str(config_path)] = _sha256(config_path)
    return hashes


def _preserve_code(out_dir: Path, config_path: Path) -> None:
    snapshot = out_dir / "code_snapshot"
    shutil.copytree(PROJECT_ROOT / "src", snapshot / "src")
    shutil.copytree(PROJECT_ROOT / "third_party", snapshot / "third_party")
    (snapshot / "scripts").mkdir()
    (snapshot / "configs").mkdir()
    shutil.copy2(Path(__file__).resolve(), snapshot / "scripts" / Path(__file__).name)
    shutil.copy2(config_path, snapshot / "configs" / config_path.name)


def _data_manifest(data_root: Path, subjects: list[int]) -> list[dict[str, Any]]:
    manifest = []
    for subject in subjects:
        resolved = eegbci.load_data(
            subjects=[subject], runs=[4, 8, 12], path=str(data_root), update_path=False
        )
        for filename in resolved:
            path = Path(filename).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Required evaluation recording is missing: {path}")
            manifest.append(
                {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path)}
            )
    return manifest


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", newline="", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary_name = handle.name
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def _atomic_numpy(path: Path, array: np.ndarray) -> None:
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary_name = handle.name
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty result artifact: {path}")
    return rows


def _with_common(rows: list[dict[str, Any]], common: dict[str, Any]) -> list[dict[str, Any]]:
    return [{**common, **row} for row in rows]


def _resume_identity_mismatches(
    prior: dict[str, Any], metadata: dict[str, Any], identity: tuple[str, ...]
) -> list[str]:
    """Compare identities after applying the same JSON tuple/list canonicalization."""
    return [
        key
        for key in identity
        if prior.get(key) != json.loads(json.dumps(metadata[key]))
    ]


def _validate_completed_task(
    task_dir: Path,
    dataset: Any,
    expected_identity: dict[str, Any],
) -> dict[str, Any]:
    identity = json.loads((task_dir / "dataset_identity.json").read_text())
    if identity != expected_identity:
        raise ValueError(f"Completed task dataset identity mismatch in {task_dir}.")
    summary = json.loads((task_dir / "summary.json").read_text())
    features = np.load(task_dir / "features.npy", allow_pickle=False)
    if features.shape != (len(dataset.y), 200) or not np.isfinite(features).all():
        raise ValueError(f"Invalid completed feature artifact in {task_dir}.")
    if _sha256(task_dir / "features.npy") != summary["features_sha256"]:
        raise ValueError(f"Feature hash mismatch in {task_dir}.")
    predictions = _read_csv(task_dir / "predictions.csv")
    if len(predictions) != len(dataset.y):
        raise ValueError(f"Prediction count mismatch in {task_dir}.")
    ordered = sorted(predictions, key=lambda row: int(row["sample_index"]))
    if [int(row["sample_index"]) for row in ordered] != list(range(len(dataset.y))):
        raise ValueError(f"Prediction sample identities mismatch in {task_dir}.")
    if not np.array_equal(
        np.asarray([int(row["y_true"]) for row in ordered]), dataset.y
    ) or not np.array_equal(
        np.asarray([int(row["test_subject"]) for row in ordered]), dataset.subject_ids
    ):
        raise ValueError(f"Prediction labels or subjects mismatch in {task_dir}.")
    _read_csv(task_dir / "outer_folds.csv")
    _read_csv(task_dir / "inner_scores.csv")
    assignments = json.loads((task_dir / "assignments.json").read_text())
    return {
        "features": features,
        "outer": _read_csv(task_dir / "outer_folds.csv"),
        "inner": _read_csv(task_dir / "inner_scores.csv"),
        "predictions": predictions,
        "summary": summary["metrics"],
        "assignments": assignments,
    }


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    config_path = args.config.resolve()
    raw_cfg = yaml.safe_load(config_path.read_text())
    protocol = raw_cfg["protocol"]
    subjects = args.subjects or protocol["subjects"]
    tasks = args.tasks or protocol["tasks"]
    if len(subjects) < 4 or len(set(subjects)) != len(subjects):
        raise ValueError("Stage C4 requires at least four unique subjects.")
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Tasks must be nonempty and unique.")
    if protocol["selection_metric"] != "auc":
        raise ValueError("Stage C4 requires per-inner-subject AUC selection.")
    if protocol["feature_source"] != "cbramod_contextual_channel_time_mean":
        raise ValueError("Unexpected Stage C4 feature source.")
    if raw_cfg["preprocessing"]["model_input_divisor"] != 100.0:
        raise ValueError("CBraMod requires the frozen 100-microvolt input unit.")
    probe_raw = raw_cfg["probe"]
    probe_cfg = NestedProbeConfig(
        c_grid=tuple(float(value) for value in probe_raw["c_grid"]),
        selection_metric="auc",
        max_iter=int(probe_raw["max_iter"]),
        class_weight=probe_raw["class_weight"],
        solver=probe_raw["solver"],
        random_state=int(probe_raw["random_state"]),
    )
    checkpoint = Path(raw_cfg["paths"]["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    data_root = Path(raw_cfg["paths"]["data_root"])
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    out_dir = args.out_dir.resolve()
    prior = None
    if args.resume:
        if not (out_dir / "metadata.json").is_file():
            raise FileNotFoundError("Resume requires an existing metadata.json.")
        prior = json.loads((out_dir / "metadata.json").read_text())
        if prior.get("status") == "complete":
            raise ValueError("Refusing to resume a complete public-probe run.")
    else:
        if out_dir.exists():
            raise FileExistsError(f"Output directory already exists: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=False)
        _preserve_code(out_dir, config_path)

    set_global_seed(probe_cfg.random_state, deterministic=False)
    device = get_device(args.device)
    model, public_provenance = load_public_cbramod(
        checkpoint, expected_channels=64
    )
    model.to(device)
    is_smoke = subjects != protocol["subjects"]
    metadata: dict[str, Any] = {
        "status": "running",
        "protocol": "retrospective_outer_subject_loso_inner_grouped_3fold",
        "analysis_role": "smoke_validation" if is_smoke else "retrospective_stage_c4_public_cbramod",
        "cohort_limitation": (
            "Nested subject-level selection prevents new outer-test tuning but does not "
            "erase historical development use of subjects 1-20."
        ),
        "comparison_policy": (
            "External-corpus public-pretrained comparator only; not compute-, parameter-, "
            "architecture-, or preprocessing-matched to EEG-LeJEPA. No best-method selection."
        ),
        "feature_source": protocol["feature_source"],
        "feature_policy": (
            "Mean over all 64-channel by four-patch contextual token embeddings before "
            "the reconstruction projection; 200 features; frozen FP32 encoder."
        ),
        "selection_rule": (
            "Maximum unweighted mean of per-subject inner-validation AUCs; ties select smaller C."
        ),
        "statistical_unit": "subject",
        "inference_policy": "Descriptive retrospective outputs; no new p-values.",
        "subjects": subjects,
        "tasks": tasks,
        "protocol_config": protocol,
        "config_path": str(config_path),
        "preprocessing": raw_cfg["preprocessing"],
        "preprocessing_policy": (
            "Documented CBraMod 0.3-75 Hz/60 Hz-notch/200 Hz recipe and 100-microvolt "
            "units; average reference follows the authors' PhysioNet downstream script. "
            "No per-epoch z-score. The released code and paper differ on amplitude scaling; "
            "the documented pretraining unit is used."
        ),
        "probe_config": asdict(probe_cfg),
        "batch_size": args.batch_size,
        "public_model": public_provenance,
        "public_model_gate": {
            "actual_weights_verified": True,
            "strict_state_loading": True,
            "variable_channel_input_verified": True,
            "four_second_native_patches": 4,
            "license_verified": "MIT source; Apache-2.0 checkpoint model card",
            "pretraining_dataset": "TUEG only according to paper and model card",
            "eegmmidb_in_pretraining": False,
            "excluded_candidates": {
                "LaBraM": "EEGMMIDB is explicitly included in pretraining.",
                "EEGPT": "PhysioMI is explicitly included in pretraining and weight terms are unresolved.",
                "BIOT": "Fixed bipolar montage cannot be constructed faithfully from EEGMMIDB.",
                "BENDR": "Requires a different 20-channel/256 Hz representation and checkpoint repair.",
            },
        },
        "task_datasets": {},
        "completed_tasks": [],
        "device": device,
        "python": sys.version,
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
        "numpy_version": version("numpy"),
        "mne_version": version("mne"),
        "command": sys.argv,
        "code_sha256": _code_hashes(config_path),
        "data_files": _data_manifest(data_root, subjects),
        "resume_count": 0,
    }
    if prior is not None:
        identity = (
            "protocol",
            "analysis_role",
            "subjects",
            "tasks",
            "protocol_config",
            "preprocessing",
            "preprocessing_policy",
            "probe_config",
            "batch_size",
            "feature_policy",
            "public_model",
            "device",
            "code_sha256",
            "data_files",
        )
        mismatches = _resume_identity_mismatches(prior, metadata, identity)
        if mismatches:
            raise ValueError(f"Public-probe resume identity mismatch: {mismatches}")
        for relative, expected_hash in prior["code_sha256"].items():
            if relative == str(config_path):
                snapshot = out_dir / "code_snapshot" / "configs" / config_path.name
            else:
                snapshot = out_dir / "code_snapshot" / relative
            if not snapshot.is_file() or _sha256(snapshot) != expected_hash:
                raise ValueError(f"Resume code snapshot is missing or modified: {relative}")
        metadata["resume_count"] = int(prior.get("resume_count", 0)) + 1
        metadata["completed_tasks"] = list(prior.get("completed_tasks", []))
        metadata["task_datasets"] = dict(prior.get("task_datasets", {}))
    atomic_write_json(out_dir / "metadata.json", metadata)

    outer_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    all_assignments: dict[str, Any] = {}
    reference_assignments = None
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

    try:
        for task in tasks:
            console.print(f"[bold]Loading {task}[/bold]")
            dataset = build_motor_imagery_dataset(
                subjects=subjects,
                data_root=data_root,
                preprocessing=pp,
                task=task,
                to_microvolts=True,
                zscore=False,
                balance_rest=True,
                balance_seed=int(protocol["rest_balance_seed"]),
            )
            if dataset.X.shape[1:] != (64, 800):
                raise ValueError(f"Unexpected CBraMod dataset shape: {dataset.X.shape}")
            dataset_identity = {
                "n_epochs": len(dataset.y),
                "n_class_0": int(np.count_nonzero(dataset.y == 0)),
                "n_class_1": int(np.count_nonzero(dataset.y == 1)),
                "n_rest_epochs_removed": dataset.n_rest_epochs_removed,
                "rest_balance_seed": dataset.rest_balance_seed,
                "X_sha256": _array_sha256(dataset.X),
                "y_sha256": _array_sha256(dataset.y),
                "subject_ids_sha256": _array_sha256(dataset.subject_ids),
            }
            if task in metadata["completed_tasks"]:
                if metadata["task_datasets"].get(task) != dataset_identity:
                    raise ValueError(f"Resume dataset identity changed for {task}.")
                completed = _validate_completed_task(
                    out_dir / f"task_{task}", dataset, dataset_identity
                )
                outer = completed["outer"]
                inner = completed["inner"]
                predictions = completed["predictions"]
                summary = completed["summary"]
                assignments = completed["assignments"]
                console.print(f"  reused committed {task}")
            else:
                console.print(dataset.summary())
                features = extract_public_cbramod_features(
                    model, dataset.X, device=device, batch_size=args.batch_size
                )
                result = nested_binary_probe_grouped_loso(
                    features,
                    dataset.y,
                    dataset.subject_ids,
                    probe_cfg,
                    inner_splits=int(protocol["inner_splits"]),
                    split_seed=int(protocol["split_seed"]),
                )
                outer = result.folds
                inner = result.inner_scores
                predictions = result.predictions
                summary = result.summary()
                assignments = {
                    str(outer_subject): {
                        str(subject): fold for subject, fold in mapping.items()
                    }
                    for outer_subject, mapping in result.assignments.items()
                }
                task_dir = out_dir / f"task_{task}"
                task_dir.mkdir(exist_ok=True)
                _atomic_numpy(task_dir / "features.npy", features)
                _atomic_csv(task_dir / "outer_folds.csv", outer)
                _atomic_csv(task_dir / "inner_scores.csv", inner)
                _atomic_csv(task_dir / "predictions.csv", predictions)
                atomic_write_json(task_dir / "assignments.json", assignments)
                atomic_write_json(task_dir / "dataset_identity.json", dataset_identity)
                atomic_write_json(
                    task_dir / "summary.json",
                    {"metrics": summary, "features_sha256": _sha256(task_dir / "features.npy")},
                )
                _validate_completed_task(task_dir, dataset, dataset_identity)
                metadata["task_datasets"][task] = dataset_identity
                metadata["completed_tasks"].append(task)
                atomic_write_json(out_dir / "metadata.json", metadata)
            if reference_assignments is None:
                reference_assignments = assignments
            elif assignments != reference_assignments:
                raise ValueError("Inner assignments differ across tasks.")
            all_assignments[task] = assignments
            common = {"task": task, "model": "cbramod_public_pretrained"}
            outer_rows.extend(_with_common(outer, common))
            inner_rows.extend(_with_common(inner, common))
            prediction_rows.extend(_with_common(predictions, common))
            summary_rows.append({**common, **summary})

        _atomic_csv(out_dir / "outer_folds.csv", outer_rows)
        _atomic_csv(out_dir / "inner_scores.csv", inner_rows)
        _atomic_csv(out_dir / "predictions.csv", prediction_rows)
        _atomic_csv(out_dir / "summary.csv", summary_rows)
        atomic_write_json(out_dir / "inner_fold_assignments.json", all_assignments)
        metadata["status"] = "complete"
        metadata["n_outer_rows"] = len(outer_rows)
        metadata["n_inner_rows"] = len(inner_rows)
        metadata["n_prediction_rows"] = len(prediction_rows)
        metadata.pop("error", None)
        atomic_write_json(out_dir / "metadata.json", metadata)
        console.print(f"[green]Saved Stage C4 public CBraMod probes to {out_dir}[/green]")
    except BaseException as exc:
        metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        atomic_write_json(out_dir / "metadata.json", metadata)
        raise


if __name__ == "__main__":
    main()

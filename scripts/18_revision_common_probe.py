"""Run the frozen Stage B1 common-protocol JEPA and random-control probes."""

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
import sklearn
import torch
import yaml
from mne.datasets import eegbci
from rich.console import Console

from eeg_slm.data import PreprocessingConfig
from eeg_slm.eval import build_motor_imagery_dataset, extract_features_jepa
from eeg_slm.eval.grouped_probe import nested_binary_probe_grouped_loso
from eeg_slm.eval.nested_probe import NestedProbeConfig
from eeg_slm.models.checkpoint import build_matched_random_control, load_eeg_lejepa_checkpoint
from eeg_slm.utils.seeding import get_device, set_global_seed

console = Console()
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/revision_common_probe.yaml"
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--tasks", nargs="+", choices=["left_right", "rest_vs_activity"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "musa"], default="auto")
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
    relative_paths = ["scripts/18_revision_common_probe.py"] + [
        str(path.relative_to(PROJECT_ROOT)) for path in source_paths
    ]
    hashes = {path: _sha256(PROJECT_ROOT / path) for path in relative_paths}
    hashes[str(config_path.resolve())] = _sha256(config_path)
    return hashes


def _data_manifest(data_root: Path, subjects: list[int]) -> list[dict[str, Any]]:
    manifest = []
    for subject in subjects:
        resolved = eegbci.load_data(
            subjects=[subject], runs=[4, 8, 12], path=str(data_root), update_path=False
        )
        for filename in resolved:
            path = Path(filename)
            if not path.is_file():
                raise FileNotFoundError(f"Required evaluation recording is missing: {path}")
            manifest.append(
                {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _sha256(path)}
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


def _with_common(rows: list[dict[str, Any]], common: dict[str, Any]) -> list[dict[str, Any]]:
    return [{**common, **row} for row in rows]


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    config_path = args.config.resolve()
    raw_cfg = yaml.safe_load(config_path.read_text())
    protocol = raw_cfg["protocol"]
    subjects = args.subjects or protocol["subjects"]
    tasks = args.tasks or protocol["tasks"]
    random_seeds = [int(seed) for seed in protocol["random_seeds"]]
    if len(subjects) < 4 or len(set(subjects)) != len(subjects):
        raise ValueError("Stage B1 requires at least four unique subjects.")
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Tasks must be nonempty and unique.")
    if not random_seeds or len(set(random_seeds)) != len(random_seeds):
        raise ValueError("Random-control seeds must be nonempty and unique.")
    if protocol["selection_metric"] != "auc" or protocol["feature_source"] != "encoder_mean":
        raise ValueError("Stage B1 requires inner AUC selection and frozen encoder_mean features.")
    ckpt = args.ckpt.resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint is not a file: {ckpt}")

    probe_raw = raw_cfg["probe"]
    probe_cfg = NestedProbeConfig(
        c_grid=tuple(float(value) for value in probe_raw["c_grid"]),
        selection_metric="auc",
        max_iter=int(probe_raw["max_iter"]),
        class_weight=probe_raw["class_weight"],
        solver=probe_raw["solver"],
        random_state=int(probe_raw["random_state"]),
    )
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(probe_cfg.random_state, deterministic=False)
    device = get_device(args.device)

    metadata: dict[str, Any] = {
        "status": "running",
        "protocol": "retrospective_outer_subject_loso_inner_grouped_3fold",
        "analysis_role": "retrospective_stage_b1_common_jepa_comparator",
        "cohort_limitation": (
            "Common inner selection prevents new outer-test tuning but does not erase "
            "historical development use of subjects 1-20."
        ),
        "comparison_policy": (
            "This is a separate common-protocol comparator, not a replacement for either "
            "earlier full-inner-LOSO analysis. No best-protocol selection is permitted."
        ),
        "feature_source": "encoder_mean",
        "selection_metric": "auc",
        "selection_rule": (
            "Maximum unweighted mean of per-subject inner-validation AUCs; ties select smaller C."
        ),
        "reported_metrics": ["accuracy", "balanced_accuracy", "auc"],
        "summary_uncertainty": "Sample SD across outer subjects (ddof=1), descriptive only.",
        "statistical_unit": "subject",
        "inference_policy": "Descriptive Stage B1 outputs; no new p-values.",
        "random_control_scope": (
            "Random seeds quantify random-encoder initialization only, not pretraining-seed "
            "variability or additional independent subjects."
        ),
        "subjects": subjects,
        "tasks": tasks,
        "random_seeds": random_seeds,
        "protocol_config": protocol,
        "config_path": str(config_path),
        "preprocessing": raw_cfg["preprocessing"],
        "probe_config": asdict(probe_cfg),
        "input_normalization": (
            "Independent per-epoch/channel z-score over that epoch's time samples; no "
            "statistics are shared across epochs or subjects."
        ),
        "task_datasets": {},
        "device": device,
        "python": sys.version,
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
        "numpy_version": version("numpy"),
        "mne_version": version("mne"),
        "command": sys.argv,
        "code_sha256": _code_hashes(config_path),
        "checkpoints": [],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    outer_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []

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
        datasets = {}
        for task in tasks:
            console.print(f"[bold]Loading {task}[/bold]")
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
            datasets[task] = dataset
            metadata["task_datasets"][task] = {
                "n_epochs": len(dataset.y),
                "n_class_0": int(np.count_nonzero(dataset.y == 0)),
                "n_class_1": int(np.count_nonzero(dataset.y == 1)),
                "n_rest_epochs_removed": dataset.n_rest_epochs_removed,
                "rest_balance_seed": dataset.rest_balance_seed,
            }
            console.print(dataset.summary())

        n_channels = {dataset.X.shape[1] for dataset in datasets.values()}
        if len(n_channels) != 1:
            raise ValueError(f"Tasks disagree on input channels: {sorted(n_channels)}")
        ckpt_hash = _sha256(ckpt)
        ckpt_key = f"{ckpt.parent.name}-{ckpt_hash[:12]}"
        pretrained = load_eeg_lejepa_checkpoint(ckpt, expected_channels=n_channels.pop())
        metadata["checkpoints"].append(
            {
                "key": ckpt_key,
                "path": str(ckpt),
                "sha256": ckpt_hash,
                "architecture": {
                    "encoder": asdict(pretrained.cfg.encoder),
                    "predictor": asdict(pretrained.cfg.predictor),
                    "num_parameters": pretrained.num_parameters,
                },
            }
        )
        reference_assignments = None
        pretrained_results = {}
        for task, dataset in datasets.items():
            console.print(f"  pretrained / {task}")
            features = extract_features_jepa(
                pretrained,
                dataset.X,
                source="encoder_mean",
                device=device,
                batch_size=args.batch_size,
            )
            result = nested_binary_probe_grouped_loso(
                features,
                dataset.y,
                dataset.subject_ids,
                probe_cfg,
                inner_splits=int(protocol["inner_splits"]),
                split_seed=int(protocol["split_seed"]),
            )
            if reference_assignments is None:
                reference_assignments = result.assignments
            elif result.assignments != reference_assignments:
                raise ValueError("Inner assignments differ across tasks.")
            pretrained_results[task] = result
            common = {
                "checkpoint": ckpt_key,
                "task": task,
                "source": "encoder_mean",
                "model_kind": "pretrained",
                "init_seed": "",
            }
            outer_rows.extend(_with_common(result.folds, common))
            inner_rows.extend(_with_common(result.inner_scores, common))
            prediction_rows.extend(_with_common(result.predictions, common))
            summary_rows.append({**common, **result.summary()})

        for seed in random_seeds:
            random_model = build_matched_random_control(pretrained, seed)
            for task, dataset in datasets.items():
                console.print(f"  random seed={seed} / {task}")
                features = extract_features_jepa(
                    random_model,
                    dataset.X,
                    source="encoder_mean",
                    device=device,
                    batch_size=args.batch_size,
                )
                result = nested_binary_probe_grouped_loso(
                    features,
                    dataset.y,
                    dataset.subject_ids,
                    probe_cfg,
                    inner_splits=int(protocol["inner_splits"]),
                    split_seed=int(protocol["split_seed"]),
                )
                if result.assignments != reference_assignments:
                    raise ValueError("Inner assignments differ across model kinds.")
                common = {
                    "checkpoint": ckpt_key,
                    "task": task,
                    "source": "encoder_mean",
                    "model_kind": "random",
                    "init_seed": seed,
                }
                outer_rows.extend(_with_common(result.folds, common))
                inner_rows.extend(_with_common(result.inner_scores, common))
                prediction_rows.extend(_with_common(result.predictions, common))
                summary_rows.append({**common, **result.summary()})
                pre_by_subject = {
                    row["test_subject"]: row for row in pretrained_results[task].folds
                }
                for random_fold in result.folds:
                    subject = random_fold["test_subject"]
                    pre_fold = pre_by_subject[subject]
                    comparison_rows.append(
                        {
                            "checkpoint": ckpt_key,
                            "task": task,
                            "source": "encoder_mean",
                            "random_seed": seed,
                            "test_subject": subject,
                            "pretrained_accuracy": pre_fold["accuracy"],
                            "random_accuracy": random_fold["accuracy"],
                            "delta_accuracy_pp": 100
                            * (pre_fold["accuracy"] - random_fold["accuracy"]),
                            "pretrained_auc": pre_fold["auc"],
                            "random_auc": random_fold["auc"],
                            "delta_auc": pre_fold["auc"] - random_fold["auc"],
                        }
                    )
            del random_model

        _write_csv(out_dir / "outer_folds.csv", outer_rows)
        _write_csv(out_dir / "inner_scores.csv", inner_rows)
        _write_csv(out_dir / "predictions.csv", prediction_rows)
        _write_csv(out_dir / "paired_random_comparisons.csv", comparison_rows)
        _write_csv(out_dir / "summary.csv", summary_rows)
        (out_dir / "inner_fold_assignments.json").write_text(
            json.dumps(
                {
                    task: {
                        str(outer): {str(subject): fold for subject, fold in mapping.items()}
                        for outer, mapping in pretrained_results[task].assignments.items()
                    }
                    for task in tasks
                },
                indent=2,
            )
            + "\n"
        )
        metadata["status"] = "complete"
        metadata["n_outer_rows"] = len(outer_rows)
        metadata["n_inner_rows"] = len(inner_rows)
        metadata["n_prediction_rows"] = len(prediction_rows)
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        console.print(f"[green]Saved Stage B1 common probes to {out_dir}[/green]")
    except BaseException as exc:
        _record_failure(out_dir, metadata, exc)
        raise


if __name__ == "__main__":
    main()

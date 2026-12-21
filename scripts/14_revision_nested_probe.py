"""Revision evaluator: nested encoder-mean probing with matched random controls.

This is a revision re-evaluation pipeline; it does not overwrite or reinterpret
the original sweep CSVs. The only feature source is encoder_mean. Logistic-regression
C and feature standardization are selected/fit inside each outer LOSO training
partition. Every checkpoint receives separate architecture-matched random models
for every requested initialization seed.

Nested probing does not erase earlier model-development use of the same subjects.
Runs on subjects 1-20 are retrospective; genuinely confirmatory claims require a
new frozen cohort/protocol.

Example (from the project root):

    python scripts/14_revision_nested_probe.py \
        --ckpts runs/clean-s51-100-10k/model_final.pt \
        --subjects $(seq 1 20) \
        --out-dir runs/revision/nested-headline-s001-020

The output directory must be new or empty. Outputs include outer-fold metrics,
all inner-validation scores, sample-level predictions, paired random-control
comparisons, summaries, and run metadata. No statistical claim of independent
LOSO training folds is implied by these outputs.
"""

from __future__ import annotations

import argparse
import csv
import glob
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
from eeg_slm.eval.nested_probe import NestedProbeConfig, nested_binary_probe_loso
from eeg_slm.models.checkpoint import (
    build_matched_random_control,
    load_eeg_lejepa_checkpoint,
)
from eeg_slm.utils.seeding import get_device, set_global_seed

console = Console()
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--ckpts", nargs="+", required=True, help="Checkpoint paths or globs.")
    parser.add_argument("--subjects", type=int, nargs="+", required=True)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["left_right", "rest_vs_activity"],
        choices=["left_right", "rest_vs_activity"],
    )
    parser.add_argument(
        "--random-seeds",
        type=int,
        nargs="+",
        default=[1001, 1002, 1003],
        help="Independent initializations for architecture-matched random controls.",
    )
    parser.add_argument(
        "--c-grid",
        type=float,
        nargs="+",
        default=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    )
    parser.add_argument(
        "--selection-metric",
        choices=["auc", "balanced_accuracy"],
        default="auc",
    )
    parser.add_argument(
        "--rest-balance-seed",
        type=int,
        default=42,
        help="Seed for the shared rest-subsampling stream; 42 preserves the original benchmark.",
    )
    parser.add_argument(
        "--keep-all-rest",
        action="store_true",
        help="Keep all rest epochs instead of constructing the label-balanced rest benchmark.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def _expand_checkpoints(patterns: list[str]) -> list[Path]:
    paths: set[Path] = set()
    for pattern in patterns:
        matches = glob.glob(pattern)
        if not matches:
            raise FileNotFoundError(f"No checkpoint matches: {pattern}")
        paths.update(Path(match).resolve() for match in matches)
    checkpoints = sorted(paths)
    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint is not a file: {path}")
    return checkpoints


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_hashes(config_path: Path) -> dict[str, str]:
    source_paths = sorted((PROJECT_ROOT / "src").rglob("*.py"))
    relative_paths = ["scripts/14_revision_nested_probe.py"] + [
        str(path.relative_to(PROJECT_ROOT)) for path in source_paths
    ]
    hashes = {path: _sha256(PROJECT_ROOT / path) for path in relative_paths}
    hashes[str(config_path.resolve())] = _sha256(config_path)
    return hashes


def _data_manifest(data_root: Path, subjects: list[int]) -> list[dict[str, Any]]:
    """Hash exactly the EDF files resolved by MNE for the evaluation tasks."""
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


def _record_failure(
    out_dir: Path, metadata: dict[str, Any], exc: BaseException
) -> None:
    metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
    metadata["error"] = f"{type(exc).__name__}: {exc}"
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _with_common(
    rows: list[dict[str, Any]], common: dict[str, Any]
) -> list[dict[str, Any]]:
    return [{**common, **row} for row in rows]


def _architecture_metadata(model: torch.nn.Module) -> dict[str, Any]:
    return {
        "encoder": asdict(model.cfg.encoder),
        "predictor": asdict(model.cfg.predictor),
        "num_parameters": model.num_parameters,
    }


def main() -> None:
    args = parse_args()
    if len(set(args.subjects)) != len(args.subjects) or len(args.subjects) < 3:
        raise ValueError("--subjects must contain at least three unique subject IDs.")
    if len(set(args.random_seeds)) != len(args.random_seeds) or not args.random_seeds:
        raise ValueError("--random-seeds must contain unique values.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    config_path = args.config.resolve()
    cfg = yaml.safe_load(config_path.read_text())
    set_global_seed(int(cfg["training"]["seed"]), deterministic=False)
    device = get_device(args.device)
    checkpoints = _expand_checkpoints(args.ckpts)
    probe_cfg = NestedProbeConfig(
        c_grid=tuple(args.c_grid),
        selection_metric=args.selection_metric,
        random_state=int(cfg["training"]["seed"]),
    )
    metadata: dict[str, Any] = {
        "status": "running",
        "protocol": "nested_binary_subject_loso",
        "analysis_role": "retrospective_revision_re-evaluation",
        "cohort_limitation": (
            "Nested C selection prevents new outer-test tuning but does not erase "
            "historical model-development use of subjects 1-20."
        ),
        "feature_source": "encoder_mean",
        "feature_source_policy": (
            "Frozen for this revision re-evaluation but historically informed; "
            "no new feature-source selection is permitted."
        ),
        "primary_selection_metric": args.selection_metric,
        "reported_metrics": ["accuracy", "balanced_accuracy", "auc"],
        "summary_uncertainty": (
            "Sample standard deviation across outer test subjects (ddof=1), "
            "reported descriptively; not a standard error."
        ),
        "statistical_unit": "subject",
        "primary_endpoint": (
            "Subject-level pretrained-minus-random AUC. For each subject, average "
            "random-control AUC over initialization seeds before computing the difference."
        ),
        "endpoint_policy": (
            "When both tasks are supplied, their AUC comparisons are retrospective "
            "co-primary endpoints with Holm correction across two task-level tests. "
            "Accuracy and balanced accuracy are secondary/descriptive. No automatic "
            "best-task, best-metric, or best-checkpoint selection is permitted."
        ),
        "random_control_scope": (
            "Random seeds quantify random-encoder initialization sensitivity only. "
            "They do not estimate pretraining-seed variability and must not be counted "
            "as additional independent subjects."
        ),
        "checkpoint_selection_policy": (
            "All supplied checkpoints are reported. Selecting the best checkpoint "
            "on the same cohort is exploratory, not confirmatory."
        ),
        "c_grid": list(probe_cfg.c_grid),
        "class_weight": probe_cfg.class_weight,
        "subjects": args.subjects,
        "tasks": args.tasks,
        "random_seeds": args.random_seeds,
        "config_path": str(config_path),
        "preprocessing": cfg["preprocessing"],
        "input_normalization": (
            "Independent per-epoch, per-channel z-score over that epoch's time "
            "samples; no statistics are shared across epochs or subjects."
        ),
        "rest_task_construction": (
            {
                "balance_rest": not args.keep_all_rest,
                "balance_seed": None if args.keep_all_rest else args.rest_balance_seed,
                "description": (
                    "All rest epochs are retained; accuracy uses natural prevalence."
                    if args.keep_all_rest
                    else "Rest epochs are subsampled only when they outnumber activity "
                    "epochs. Actual class counts and removals are recorded per task."
                ),
            }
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
        "checkpoint_architecture_note": (
            "Base/large tensor shapes are checked by strict state loading. "
            "Original training scripts fix four attention heads, positional "
            "embeddings, and MLP ratios; SIGReg slice count is not a state-dict "
            "attribute and does not affect encoder_mean feature extraction."
        ),
        "checkpoints": [],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    try:
        pp = PreprocessingConfig(
            bandpass_low_hz=cfg["preprocessing"]["bandpass_low_hz"],
            bandpass_high_hz=cfg["preprocessing"]["bandpass_high_hz"],
            notch_hz=cfg["preprocessing"]["notch_hz"],
            reference=cfg["preprocessing"]["reference"],
            resample_hz=cfg["preprocessing"]["resample_hz"],
            epoch_length_s=cfg["preprocessing"]["epoch_length_s"],
            epoch_overlap_s=cfg["preprocessing"]["epoch_overlap_s"],
        )
        data_root = Path(cfg["paths"]["data_root"])
        if not data_root.is_absolute():
            data_root = PROJECT_ROOT / data_root
        metadata["data_files"] = _data_manifest(data_root, args.subjects)

        datasets = {}
        for task in args.tasks:
            console.print(f"[bold]Loading {task}[/bold]")
            datasets[task] = build_motor_imagery_dataset(
                subjects=args.subjects,
                data_root=data_root,
                preprocessing=pp,
                task=task,
                balance_rest=not args.keep_all_rest,
                balance_seed=args.rest_balance_seed,
            )
            console.print(datasets[task].summary())
            metadata["task_datasets"][task] = {
                "n_epochs": len(datasets[task].y),
                "n_class_0": int(np.count_nonzero(datasets[task].y == 0)),
                "n_class_1": int(np.count_nonzero(datasets[task].y == 1)),
                "n_rest_epochs_removed": datasets[task].n_rest_epochs_removed,
                "rest_balance_seed": datasets[task].rest_balance_seed,
            }
        n_channels = {ds.X.shape[1] for ds in datasets.values()}
        if len(n_channels) != 1:
            raise ValueError(f"Tasks disagree on input channels: {sorted(n_channels)}")
        n_channels_value = n_channels.pop()
    except BaseException as exc:
        _record_failure(out_dir, metadata, exc)
        raise

    outer_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []

    try:
        for ckpt in checkpoints:
            ckpt_hash = _sha256(ckpt)
            ckpt_key = f"{ckpt.parent.name}-{ckpt_hash[:12]}"
            console.print(f"[bold]Loading checkpoint {ckpt_key}[/bold]")
            pretrained = load_eeg_lejepa_checkpoint(
                ckpt, expected_channels=n_channels_value
            )
            architecture = _architecture_metadata(pretrained)
            metadata["checkpoints"].append(
                {
                    "key": ckpt_key,
                    "path": str(ckpt),
                    "sha256": ckpt_hash,
                    "architecture": architecture,
                }
            )
            pretrained_results = {}
            for task, ds in datasets.items():
                console.print(f"  pretrained / {task}")
                features = extract_features_jepa(
                    pretrained,
                    ds.X,
                    source="encoder_mean",
                    device=device,
                    batch_size=args.batch_size,
                )
                result = nested_binary_probe_loso(
                    features, ds.y, ds.subject_ids, cfg=probe_cfg
                )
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

            for seed in args.random_seeds:
                random_model = build_matched_random_control(pretrained, seed)
                for task, ds in datasets.items():
                    console.print(f"  random seed={seed} / {task}")
                    features = extract_features_jepa(
                        random_model,
                        ds.X,
                        source="encoder_mean",
                        device=device,
                        batch_size=args.batch_size,
                    )
                    result = nested_binary_probe_loso(
                        features, ds.y, ds.subject_ids, cfg=probe_cfg
                    )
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
            del pretrained

        _write_csv(out_dir / "outer_folds.csv", outer_rows)
        _write_csv(out_dir / "inner_scores.csv", inner_rows)
        _write_csv(out_dir / "predictions.csv", prediction_rows)
        _write_csv(out_dir / "paired_random_comparisons.csv", comparison_rows)
        _write_csv(out_dir / "summary.csv", summary_rows)
        metadata["status"] = "complete"
        metadata["n_outer_rows"] = len(outer_rows)
        metadata["n_inner_rows"] = len(inner_rows)
        metadata["n_prediction_rows"] = len(prediction_rows)
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        console.print(f"[green]Saved revision evaluation to {out_dir}[/green]")
    except BaseException as exc:
        _record_failure(out_dir, metadata, exc)
        raise


if __name__ == "__main__":
    main()

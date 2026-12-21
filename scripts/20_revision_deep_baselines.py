"""Run frozen Stage B2 deep baselines or the Stage B3 initialization control."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import signal
import sys
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sklearn
import torch
import yaml
from mne.datasets import eegbci
from rich.console import Console
from torch import nn

from eeg_slm.data import PreprocessingConfig
from eeg_slm.eval import build_motor_imagery_dataset
from eeg_slm.eval.nested_deep import (
    DeepTrainConfig,
    atomic_write_json,
    load_deep_checkpoint,
    nested_deep_loso,
    save_deep_checkpoint,
)
from eeg_slm.models import (
    EEGClassifier,
    EEGClassifierConfig,
    EEGNet,
    EEGNetConfig,
    ShallowConvNet,
    ShallowConvNetConfig,
)
from eeg_slm.models.checkpoint import load_eeg_lejepa_checkpoint
from eeg_slm.utils.seeding import get_device

console = Console()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURES = ("supervised_jepa", "eegnet", "shallow_convnet")


def _handle_sigterm(signum, frame) -> None:
    """Convert termination into the same fail-closed metadata path as Ctrl-C."""
    raise KeyboardInterrupt(f"Received signal {signum}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/revision_deep.yaml"
    )
    parser.add_argument("--reference-ckpt", type=Path, default=PROJECT_ROOT / "runs/clean-s51-100-10k/model_final.pt")
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--tasks", nargs="+", choices=["left_right", "rest_vs_activity"])
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES)
    parser.add_argument(
        "--initialization",
        choices=["random", "pretrained"],
        default="random",
        help=(
            "Pretrained is the Stage B3 encoder-only initialization control and is "
            "valid only with --architectures supervised_jepa."
        ),
    )
    parser.add_argument("--max-steps", type=int, help="Explicit smoke-test override only.")
    parser.add_argument("--eval-every", type=int, help="Explicit smoke-test override only.")
    parser.add_argument("--patience", type=int, help="Explicit smoke-test override only.")
    parser.add_argument("--min-steps", type=int, help="Explicit smoke-test override only.")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "musa"], default="auto")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help=(
            "Require deterministic PyTorch algorithms and a fixed cuBLAS workspace. "
            "This selects reproducible kernels without changing the scientific protocol."
        ),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume only from committed complete-outer-fold checkpoints; never reuse final CSVs.",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_hashes(config_path: Path) -> dict[str, str]:
    source_paths = sorted((PROJECT_ROOT / "src").rglob("*.py"))
    relative_paths = ["scripts/20_revision_deep_baselines.py"] + [
        str(path.relative_to(PROJECT_ROOT)) for path in source_paths
    ]
    hashes = {path: _sha256(PROJECT_ROOT / path) for path in relative_paths}
    hashes[str(config_path)] = _sha256(config_path)
    return hashes


def _preserve_code(out_dir: Path, config_path: Path) -> None:
    snapshot = out_dir / "code_snapshot"
    shutil.copytree(PROJECT_ROOT / "src", snapshot / "src")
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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically replace a final CSV; readers never observe a partial file."""
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", newline="", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary_name = handle.name
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def _with_common(rows: list[dict[str, Any]], common: dict[str, Any]) -> list[dict[str, Any]]:
    return [{**common, **row} for row in rows]


def _model_factory(
    architecture: str,
    raw_cfg: dict[str, Any],
    n_channels: int,
    n_times: int,
    reference_encoder=None,
    pretrained_encoder_state: dict[str, torch.Tensor] | None = None,
) -> Callable[[], nn.Module]:
    if pretrained_encoder_state is not None and architecture != "supervised_jepa":
        raise ValueError("Pretrained encoder initialization is defined only for supervised JEPA.")
    if architecture == "supervised_jepa":
        if reference_encoder is None:
            raise ValueError("The supervised JEPA architecture requires reference encoder metadata.")
        configured_dropout = float(raw_cfg["architectures"][architecture]["dropout"])
        if configured_dropout != reference_encoder.dropout:
            raise ValueError("Supervised JEPA dropout must exactly match the reference encoder.")
        encoder_cfg = copy.deepcopy(reference_encoder)

        def make_supervised() -> nn.Module:
            # Construct the same seed-controlled random classifier as Stage B2.
            # Loading afterward overwrites only the encoder, preserving head/RNG identity.
            model = EEGClassifier(
                EEGClassifierConfig(encoder=copy.deepcopy(encoder_cfg), n_classes=2)
            )
            if pretrained_encoder_state is not None:
                expected_keys = set(model.encoder.state_dict())
                if set(pretrained_encoder_state) != expected_keys:
                    raise ValueError("Pretrained encoder state keys differ from the classifier encoder.")
                model.encoder.load_state_dict(pretrained_encoder_state, strict=True)
            return model

        return make_supervised
    if architecture == "eegnet":
        settings = raw_cfg["architectures"][architecture]

        def make_eegnet() -> nn.Module:
            return EEGNet(EEGNetConfig(n_channels=n_channels, n_times=n_times, **settings))

        return make_eegnet
    if architecture == "shallow_convnet":
        settings = raw_cfg["architectures"][architecture]

        def make_shallow() -> nn.Module:
            return ShallowConvNet(
                ShallowConvNetConfig(n_channels=n_channels, n_times=n_times, **settings)
            )

        return make_shallow
    raise ValueError(f"Unknown architecture: {architecture}")


def _summarize(
    result, task: str, architecture: str, initialization: str
) -> list[dict[str, Any]]:
    rows = []
    for seed in sorted({row["final_seed"] for row in result.folds}):
        folds = [row for row in result.folds if row["final_seed"] == seed]
        summary = {
            "task": task,
            "architecture": architecture,
            "initialization": initialization,
            "summary_level": "seed_specific",
            "final_seed": seed,
            "n_subjects": len(folds),
        }
        for metric in ("accuracy", "balanced_accuracy", "auc"):
            values = np.asarray([row[metric] for row in folds], dtype=np.float64)
            summary[f"mean_{metric}"] = float(values.mean())
            summary[f"std_{metric}"] = float(values.std(ddof=1))
        rows.append(summary)
    subjects = sorted({row["test_subject"] for row in result.folds})
    summary = {
        "task": task,
        "architecture": architecture,
        "initialization": initialization,
        "summary_level": "seed_averaged_subject",
        "final_seed": "",
        "n_subjects": len(subjects),
    }
    for metric in ("accuracy", "balanced_accuracy", "auc"):
        subject_values = []
        for subject in subjects:
            values = [
                float(row[metric])
                for row in result.folds
                if row["test_subject"] == subject
            ]
            subject_values.append(np.mean(values))
        values = np.asarray(subject_values, dtype=np.float64)
        summary[f"mean_{metric}"] = float(values.mean())
        summary[f"std_{metric}"] = float(values.std(ddof=1))
    rows.append(summary)
    return rows


def main() -> None:
    args = parse_args()
    if args.deterministic:
        # Set before the first CUDA/context query. Strict mode fails loudly if an
        # operation lacks a deterministic implementation instead of silently drifting.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    config_path = args.config.resolve()
    raw_cfg = yaml.safe_load(config_path.read_text())
    protocol = raw_cfg["protocol"]
    subjects = args.subjects or protocol["subjects"]
    tasks = args.tasks or protocol["tasks"]
    architectures = args.architectures or protocol["architectures"]
    if len(subjects) < 4 or len(set(subjects)) != len(subjects):
        raise ValueError("Stage B2 requires at least four unique subjects.")
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Tasks must be nonempty and unique.")
    if not architectures or len(set(architectures)) != len(architectures):
        raise ValueError("Architectures must be nonempty and unique.")
    if args.initialization == "pretrained" and architectures != ["supervised_jepa"]:
        raise ValueError(
            "Stage B3 pretrained initialization requires exactly --architectures supervised_jepa."
        )
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else int(raw_cfg["training"]["max_steps"])
    )
    if max_steps <= 0:
        raise ValueError("max_steps must be positive.")
    early_overrides = {
        "eval_every": args.eval_every,
        "patience": args.patience,
        "min_steps": args.min_steps,
    }
    is_smoke = (
        subjects != protocol["subjects"]
        or tasks != protocol["tasks"]
        or max_steps != int(raw_cfg["training"]["max_steps"])
        or any(
            value is not None and value != int(raw_cfg["training"][key])
            for key, value in early_overrides.items()
        )
    )
    out_dir = args.out_dir.resolve()
    prior_metadata = None
    if args.resume:
        if not out_dir.is_dir() or not (out_dir / "metadata.json").is_file():
            raise FileNotFoundError("Resume requires an existing run directory and metadata.json.")
        prior_metadata = json.loads((out_dir / "metadata.json").read_text())
        if prior_metadata.get("status") == "complete":
            raise ValueError("Refusing to resume a complete run.")
    else:
        if out_dir.exists():
            raise FileExistsError(f"Output directory already exists: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=False)
        _preserve_code(out_dir, config_path)
    device = get_device(args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is not available.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was explicitly requested but is not available.")
    if device == "musa":
        try:
            import torch_musa  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("MUSA requires the official torch_musa package.") from exc
        if not torch.musa.is_available():
            raise RuntimeError("MUSA was explicitly requested but is not available.")
    training_raw = raw_cfg["training"]
    train_cfg = DeepTrainConfig(
        max_steps=max_steps,
        batch_size=int(training_raw["batch_size"]),
        eval_batch_size=int(training_raw["eval_batch_size"]),
        learning_rates=tuple(float(value) for value in training_raw["learning_rates"]),
        weight_decay=float(training_raw["weight_decay"]),
        adam_betas=tuple(float(value) for value in training_raw["adam_betas"]),
        warmup_steps=int(training_raw["warmup_steps"]),
        grad_clip=float(training_raw["grad_clip"]),
        inner_splits=int(protocol["inner_splits"]),
        split_seed=int(protocol["split_seed"]),
        inner_seed=int(protocol["inner_seed"]),
        final_seeds=tuple(int(value) for value in protocol["final_seeds"]),
        early_stopping=bool(training_raw.get("early_stopping", False)),
        eval_every=int(
            args.eval_every if args.eval_every is not None else training_raw.get("eval_every", 10)
        ),
        patience=int(
            args.patience if args.patience is not None else training_raw.get("patience", 5)
        ),
        min_steps=int(
            args.min_steps if args.min_steps is not None else training_raw.get("min_steps", 50)
        ),
    )
    metadata: dict[str, Any] = {
        "status": "running",
        "protocol": (
            "retrospective_outer_subject_loso_inner_grouped_3fold_early_stopping"
            if train_cfg.early_stopping
            else "retrospective_outer_subject_loso_inner_grouped_3fold_fixed_budget"
        ),
        "analysis_role": (
            "smoke_validation"
            if is_smoke
            else (
                "retrospective_stage_b3_pretrained_initialization"
                if args.initialization == "pretrained"
                else "retrospective_stage_b2_deep"
            )
        ),
        "initialization": args.initialization,
        "cohort_limitation": (
            "Inner selection prevents new outer-test tuning but does not erase historical "
            "development use of subjects 1-20. No confirmatory claim is permitted."
        ),
        "selection_rule": (
            "Evaluate inner-subject AUC every 10 steps; earliest best checkpoint, minimum "
            "50 steps, patience five evaluations. Select learning rate by the unweighted "
            "mean of all 19 best-checkpoint subject AUCs; final budget is the median of "
            "the three selected-rate inner best steps. No outer-test influence."
            if train_cfg.early_stopping
            else "Maximum unweighted mean of per-subject inner-validation AUCs; ties select "
            "the smaller learning rate. Fixed 300-step full protocol; no early stopping."
        ),
        "seed_policy": (
            "One fixed inner-tuning seed; three final seeds quantify optimization sensitivity. "
            "Average metrics within subject over final seeds before cross-method comparisons."
        ),
        "inference_policy": "Descriptive only; no new p-values or best-method selection.",
        "subjects": subjects,
        "tasks": tasks,
        "architectures": architectures,
        "protocol_config": protocol,
        "training_config": asdict(train_cfg),
        "effective_warmup_steps": min(train_cfg.warmup_steps, train_cfg.max_steps),
        "architecture_config": raw_cfg["architectures"],
        "preprocessing": raw_cfg["preprocessing"],
        "config_path": str(config_path),
        "device": device,
        "deterministic_algorithms": bool(args.deterministic),
        "cublas_workspace_config": (
            os.environ.get("CUBLAS_WORKSPACE_CONFIG") if args.deterministic else None
        ),
        "deterministic_hardware_claim": False,
        "python": sys.version,
        "torch_version": torch.__version__,
        "numpy_version": version("numpy"),
        "sklearn_version": sklearn.__version__,
        "mne_version": version("mne"),
        "command": sys.argv,
        "code_sha256": _code_hashes(config_path),
        "task_datasets": {},
        "model_details": {},
        "reference_checkpoint": None,
        "hardware": {
            "torch_cuda_version": torch.version.cuda,
            "cuda_device_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "cuda_capability": list(torch.cuda.get_device_capability(0)) if device == "cuda" else None,
            "musa_device_name": torch.musa.get_device_name(0) if device == "musa" else None,
        },
        "checkpoint_policy": (
            "Commit a durable immutable generation after every complete outer fold; "
            "CURRENT.json changes atomically after the generation is complete. Resume skips "
            "only folds whose final seeds, inner runs/scores, predictions, and assignments validate."
        ),
        "progress": {},
        "resume_count": 0,
    }
    if prior_metadata is not None:
        identity_keys = (
            "protocol",
            "analysis_role",
            "initialization",
            "subjects",
            "tasks",
            "architectures",
            "protocol_config",
            "training_config",
            "effective_warmup_steps",
            "architecture_config",
            "preprocessing",
            "device",
            "deterministic_algorithms",
            "cublas_workspace_config",
            "code_sha256",
        )
        mismatches = [
            key
            for key in identity_keys
            if prior_metadata.get(key) != json.loads(json.dumps(metadata[key]))
        ]
        if mismatches:
            raise ValueError(f"Resume identity mismatch: {mismatches}")
        for relative, expected_hash in prior_metadata["code_sha256"].items():
            if relative == str(config_path):
                snapshot = out_dir / "code_snapshot" / "configs" / config_path.name
            else:
                snapshot = out_dir / "code_snapshot" / relative
            if not snapshot.is_file() or _sha256(snapshot) != expected_hash:
                raise ValueError(f"Resume code snapshot is missing or modified: {relative}")
        metadata["resume_count"] = int(prior_metadata.get("resume_count", 0)) + 1
        metadata["original_command"] = prior_metadata.get(
            "original_command", prior_metadata.get("command")
        )
    atomic_write_json(out_dir / "metadata.json", metadata)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    outer_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    inner_run_rows: list[dict[str, Any]] = []
    inner_history_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    assignments_by_task: dict[str, Any] = {}

    try:
        data_root = Path(raw_cfg["paths"]["data_root"])
        if not data_root.is_absolute():
            data_root = PROJECT_ROOT / data_root
        metadata["data_files"] = _data_manifest(data_root, subjects)
        if prior_metadata is not None and prior_metadata.get("data_files") is not None:
            if prior_metadata["data_files"] != metadata["data_files"]:
                raise ValueError("Resume EDF manifest differs from the original run.")
        atomic_write_json(out_dir / "metadata.json", metadata)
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
        shapes = {(dataset.X.shape[1], dataset.X.shape[2]) for dataset in datasets.values()}
        if len(shapes) != 1:
            raise ValueError(f"Tasks disagree on input shape: {sorted(shapes)}")
        n_channels, n_times = next(iter(shapes))

        reference_encoder = None
        pretrained_encoder_state = None
        if "supervised_jepa" in architectures:
            reference_ckpt = args.reference_ckpt.resolve()
            reference = load_eeg_lejepa_checkpoint(reference_ckpt, expected_channels=n_channels)
            reference_encoder = copy.deepcopy(reference.cfg.encoder)
            metadata["reference_checkpoint"] = {
                "path": str(reference_ckpt),
                "sha256": _sha256(reference_ckpt),
                "encoder_config": asdict(reference_encoder),
                "weights_loaded_into_supervised_model": args.initialization == "pretrained",
            }
            if args.initialization == "pretrained":
                # Clone once on CPU; every fit strictly copies this identical state after
                # constructing its seed-matched random encoder and classification head.
                pretrained_encoder_state = {
                    key: value.detach().cpu().clone()
                    for key, value in reference.encoder.state_dict().items()
                }
                metadata["reference_checkpoint"].update(
                    {
                        "loading_scope": (
                            "Complete encoder parameters and BatchNorm buffers only; "
                            "classification head remains seed-matched random; no predictor "
                            "or optimizer state is loaded."
                        ),
                        "n_loaded_encoder_tensors": len(pretrained_encoder_state),
                        "all_parameters_trainable": True,
                    }
                )
            if (
                prior_metadata is not None
                and prior_metadata.get("reference_checkpoint") is not None
                and prior_metadata["reference_checkpoint"] != metadata["reference_checkpoint"]
            ):
                raise ValueError("Resume reference checkpoint identity differs from the original run.")

        n_subjects = len(subjects)
        for architecture in architectures:
            factory = _model_factory(
                architecture,
                raw_cfg,
                n_channels,
                n_times,
                reference_encoder=reference_encoder,
                pretrained_encoder_state=pretrained_encoder_state,
            )
            sample = factory()
            if pretrained_encoder_state is not None:
                sample_state = sample.encoder.state_dict()
                if any(
                    not torch.equal(sample_state[key], pretrained_encoder_state[key])
                    for key in pretrained_encoder_state
                ):
                    raise RuntimeError("The sample classifier did not load the exact encoder state.")
            metadata["model_details"][architecture] = {
                "n_parameters": sample.num_parameters,
                "training": (
                    "end_to_end_from_pretrained_encoder_initialization"
                    if args.initialization == "pretrained"
                    else "end_to_end_from_random_initialization"
                ),
                "all_parameters_trainable": all(
                    parameter.requires_grad for parameter in sample.parameters()
                ),
            }
            del sample
            for task, dataset in datasets.items():
                console.print(f"[bold]{architecture} / {task}[/bold]")
                checkpoint_root = out_dir / "checkpoints" / architecture / task
                loaded = load_deep_checkpoint(checkpoint_root, task, architecture)
                initial_result = loaded[0] if loaded is not None else None
                progress_key = f"{architecture}/{task}"
                if loaded is not None:
                    metadata["progress"][progress_key] = loaded[1]
                    console.print(
                        f"Restored {len(loaded[1]['completed_outer_subjects'])}/"
                        f"{len(subjects)} complete outer folds for {progress_key}"
                    )

                def persist_checkpoint(
                    current_result,
                    *,
                    root=checkpoint_root,
                    key=progress_key,
                    task_name=task,
                    architecture_name=architecture,
                    total_subjects=n_subjects,
                ):
                    progress = save_deep_checkpoint(
                        root, task_name, architecture_name, current_result
                    )
                    metadata["progress"][key] = progress
                    atomic_write_json(out_dir / "metadata.json", metadata)
                    console.print(
                        f"Committed {key}: {len(progress['completed_outer_subjects'])}/"
                        f"{total_subjects} outer folds"
                    )

                atomic_write_json(out_dir / "metadata.json", metadata)
                result = nested_deep_loso(
                    factory,
                    dataset.X,
                    dataset.y,
                    dataset.subject_ids,
                    train_cfg,
                    device=device,
                    verbose=True,
                    initial_result=initial_result,
                    checkpoint_callback=persist_checkpoint,
                )
                common = {
                    "task": task,
                    "architecture": architecture,
                    "initialization": args.initialization,
                }
                outer_rows.extend(_with_common(result.folds, common))
                inner_rows.extend(_with_common(result.inner_scores, common))
                inner_run_rows.extend(_with_common(result.inner_runs, common))
                inner_history_rows.extend(_with_common(result.inner_history, common))
                prediction_rows.extend(_with_common(result.predictions, common))
                summary_rows.extend(
                    _summarize(result, task, architecture, args.initialization)
                )
                serialized = {
                    str(outer): {str(subject): fold for subject, fold in mapping.items()}
                    for outer, mapping in result.assignments.items()
                }
                if task in assignments_by_task and assignments_by_task[task] != serialized:
                    raise ValueError("Inner assignments differ across architectures.")
                assignments_by_task[task] = serialized

        _write_csv(out_dir / "outer_folds.csv", outer_rows)
        _write_csv(out_dir / "inner_scores.csv", inner_rows)
        _write_csv(out_dir / "inner_training_runs.csv", inner_run_rows)
        if train_cfg.early_stopping:
            _write_csv(out_dir / "inner_validation_history.csv", inner_history_rows)
        _write_csv(out_dir / "predictions.csv", prediction_rows)
        _write_csv(out_dir / "summary.csv", summary_rows)
        atomic_write_json(out_dir / "inner_fold_assignments.json", assignments_by_task)
        metadata["status"] = "complete"
        metadata["n_outer_rows"] = len(outer_rows)
        metadata["n_inner_rows"] = len(inner_rows)
        metadata["n_inner_training_runs"] = len(inner_run_rows)
        metadata["n_inner_history_rows"] = len(inner_history_rows)
        metadata["n_prediction_rows"] = len(prediction_rows)
        metadata.pop("error", None)
        atomic_write_json(out_dir / "metadata.json", metadata)
        console.print(f"[green]Saved {args.initialization} initialization evaluation to {out_dir}[/green]")
    except BaseException as exc:
        metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        atomic_write_json(out_dir / "metadata.json", metadata)
        raise


if __name__ == "__main__":
    main()

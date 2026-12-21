"""Independently validate Stage C pretraining completion, checkpoints, and identities."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eeg_slm.eval.nested_deep import atomic_write_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FULL_SUBJECTS = list(range(51, 101))
FULL_SEEDS = {42, 4201, 4202}
OBJECTIVES = {"sigreg", "masked_reconstruction"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allow-smoke", action="store_true")
    parser.add_argument("--skip-local-data-hashes", action="store_true")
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
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".pending")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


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


def _validate_snapshots(run_dir: Path, metadata: dict[str, Any]) -> int:
    config_path = Path(metadata["config_path"])
    for relative, expected in metadata["code_sha256"].items():
        snapshot = (
            run_dir / "code_snapshot/configs" / config_path.name
            if relative == str(config_path)
            else run_dir / "code_snapshot" / relative
        )
        if not snapshot.is_file() or _sha256(snapshot) != expected:
            raise ValueError(f"Missing or modified pretraining source snapshot: {snapshot}")
    return len(metadata["code_sha256"])


def _verify_local_data(metadata: dict[str, Any]) -> int:
    data_root = (
        PROJECT_ROOT
        / "data/raw/MNE-eegbci-data/files/eegmmidb/1.0.0"
    )
    for item in metadata["data_files"]:
        remote = Path(item["path"])
        local = data_root / remote.parent.name / remote.name
        if not local.is_file() or local.stat().st_size != int(item["bytes"]) or _sha256(local) != item["sha256"]:
            raise ValueError(f"Local raw-data identity mismatch: {local}")
    return len(metadata["data_files"])


def _tensor_map(payload: Any) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload is not a dictionary")
    return {key: value for key, value in payload.items() if isinstance(value, torch.Tensor)}


def _validate_final_checkpoint(run_dir: Path, metadata: dict[str, Any]) -> dict[str, int]:
    final_path = run_dir / "model_final.pt"
    if not final_path.is_file() or _sha256(final_path) != metadata.get("model_final_sha256"):
        raise ValueError(f"Final checkpoint hash mismatch: {run_dir}")
    final = torch.load(final_path, map_location="cpu", weights_only=True)
    training = torch.load(run_dir / "training_checkpoint.pt", map_location="cpu", weights_only=True)
    if training.get("format") != "stage_c_training_checkpoint_v1":
        raise ValueError(f"Unexpected training-checkpoint format: {run_dir}")
    if int(training["completed_steps"]) != int(metadata["completed_steps"]):
        raise ValueError(f"Final training-checkpoint progress mismatch: {run_dir}")
    for key in ("model_state", "optimizer_state", "scheduler_state", "torch_rng_state"):
        if key not in training:
            raise ValueError(f"Training checkpoint lacks {key}: {run_dir}")
    training_model = training["model_state"]
    objective = metadata["objective"]
    if objective == "sigreg":
        if not isinstance(final, dict) or set(final) != set(training_model):
            raise ValueError(f"SIGReg final/training model keys differ: {run_dir}")
        comparisons = {key: (final[key], training_model[key]) for key in final}
    else:
        if final.get("format") != "eeg_lejepa_encoder_only_v1":
            raise ValueError(f"Masked final checkpoint is not encoder-only: {run_dir}")
        if final.get("objective") != "masked_patch_reconstruction":
            raise ValueError(f"Masked final objective mismatch: {run_dir}")
        if int(final.get("pretraining_seed")) != int(metadata["seed"]):
            raise ValueError(f"Masked final seed mismatch: {run_dir}")
        if not math.isclose(float(final.get("mask_ratio")), 0.25, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Masked final mask ratio mismatch: {run_dir}")
        if "decoder_state_dict" in final:
            raise ValueError(f"Masked decoder was retained unexpectedly: {run_dir}")
        encoder = final["encoder_state_dict"]
        expected_keys = {
            key.removeprefix("encoder.") for key in training_model if key.startswith("encoder.")
        }
        if set(encoder) != expected_keys:
            raise ValueError(f"Masked final/training encoder keys differ: {run_dir}")
        comparisons = {
            key: (encoder[key], training_model[f"encoder.{key}"]) for key in encoder
        }
    if not comparisons:
        raise ValueError(f"No final model tensors found: {run_dir}")
    for key, (left, right) in comparisons.items():
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
            raise ValueError(f"Non-tensor final model entry {key}: {run_dir}")
        if not torch.equal(left, right):
            raise ValueError(f"Final and training-checkpoint tensors differ for {key}: {run_dir}")
        if (left.is_floating_point() or left.is_complex()) and not torch.isfinite(left).all():
            raise ValueError(f"Non-finite final tensor {key}: {run_dir}")
    all_training_tensors = _tensor_map(training_model)
    if len(all_training_tensors) != len(training_model):
        raise ValueError(f"Training model state contains non-tensor entries: {run_dir}")
    return {
        "n_final_tensors_checked": len(comparisons),
        "n_training_model_tensors_checked": len(all_training_tensors),
    }


def _load_run(label: str, run_dir: Path, allow_smoke: bool, skip_local_data: bool) -> dict[str, Any]:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError(f"Incomplete pretraining run: {run_dir}")
    if metadata.get("protocol") != "retrospective_stage_c_matched_pretraining":
        raise ValueError(f"Unexpected pretraining protocol: {label}")
    if not allow_smoke and metadata.get("analysis_role") != "retrospective_pretraining_evidence":
        raise ValueError(f"Smoke or unexpected run cannot enter full pretraining evidence: {label}")
    objective = metadata.get("objective")
    seed = int(metadata.get("seed", -1))
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown pretraining objective for {label}: {objective}")
    if not allow_smoke:
        cfg = metadata["training_config"]
        if metadata["subjects"] != FULL_SUBJECTS or metadata["runs"] != [4, 8, 12]:
            raise ValueError(f"Full pretraining cohort/runs mismatch: {label}")
        if seed not in FULL_SEEDS or metadata.get("device") != "cuda":
            raise ValueError(f"Full pretraining seed/device mismatch: {label}")
        expected = {
            "n_steps": 10000, "batch_size": 64, "learning_rate": 0.001,
            "weight_decay": 0.05, "adam_betas": [0.9, 0.95], "warmup_steps": 30,
            "min_lr_ratio": 0.1, "grad_clip": 1.0, "log_every": 10,
            "checkpoint_every": 500, "use_bf16": True,
        }
        for key, value in expected.items():
            if cfg.get(key) != value:
                raise ValueError(f"Frozen pretraining setting mismatch for {label}: {key}={cfg.get(key)}")
        if int(metadata.get("completed_steps", -1)) != 10000:
            raise ValueError(f"Pretraining did not complete 10,000 steps: {label}")
        exit_path = run_dir.with_suffix(".exit")
        if not exit_path.is_file() or exit_path.read_text().strip() != "0":
            raise ValueError(f"Missing or nonzero pretraining exit status: {exit_path}")
    cfg = metadata["training_config"]
    steps = int(cfg["n_steps"])
    log_every = int(cfg["log_every"])
    logs = _rows(run_dir / "train_log.csv")
    expected_steps = [step for step in range(steps) if step % log_every == 0]
    if (steps - 1) not in expected_steps:
        expected_steps.append(steps - 1)
    actual_steps = [int(row["step"]) for row in logs]
    if actual_steps != expected_steps or len(logs) != int(metadata["n_log_rows"]):
        raise ValueError(f"Training log does not exactly match scheduled rows: {label}")
    for row in logs:
        for key, value in row.items():
            if key != "step" and not np.isfinite(float(value)):
                raise ValueError(f"Non-finite training-log value {key}: {label}")
    objective_loss = "pred_loss" if objective == "sigreg" else "reconstruction_loss"
    if any(objective_loss not in row for row in logs):
        raise ValueError(f"Missing objective-specific loss in training log: {label}")
    n_snapshots = _validate_snapshots(run_dir, metadata)
    n_local_data = 0 if skip_local_data else _verify_local_data(metadata)
    tensor_counts = _validate_final_checkpoint(run_dir, metadata)
    return {
        "label": label, "path": run_dir, "metadata": metadata, "logs": logs,
        "n_snapshot_hashes": n_snapshots, "n_local_data_hashes": n_local_data,
        **tensor_counts,
    }


def _training_identity(metadata: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metadata["training_config"].items() if key != "seed"}


def main() -> None:
    args = parse_args()
    runs = []
    labels = set()
    objective_seeds = set()
    for value in args.run:
        label, path = _labeled_path(value)
        if label in labels:
            raise ValueError(f"Duplicate pretraining-run label: {label}")
        run = _load_run(label, path, args.allow_smoke, args.skip_local_data_hashes)
        identity = (run["metadata"]["objective"], int(run["metadata"]["seed"]))
        if identity in objective_seeds:
            raise ValueError(f"Duplicate objective/seed pretraining run: {identity}")
        objective_seeds.add(identity)
        labels.add(label)
        runs.append(run)
    if not args.allow_smoke:
        expected = {(objective, seed) for objective in OBJECTIVES for seed in FULL_SEEDS}
        if objective_seeds != expected:
            raise ValueError(f"Full pretraining matrix mismatch: {objective_seeds} != {expected}")
    reference = runs[0]["metadata"]
    for run in runs[1:]:
        metadata = run["metadata"]
        keys = ("subjects", "runs", "channel_subset", "preprocessing", "model_config", "batch_order")
        mismatches = [key for key in keys if reference.get(key) != metadata.get(key)]
        if _training_identity(reference) != _training_identity(metadata):
            mismatches.append("training_config_except_seed")
        if reference["code_sha256"] != metadata["code_sha256"]:
            mismatches.append("code_sha256")
        if _data_signature(reference) != _data_signature(metadata):
            mismatches.append("data_files")
        if mismatches:
            raise ValueError(f"Matched pretraining identity mismatch {runs[0]['label']} vs {run['label']}: {mismatches}")

    summary_rows = []
    for run in runs:
        metadata = run["metadata"]
        logs = run["logs"]
        elapsed = sum(float(row["wall_dt_s"]) for row in logs)
        summary_rows.append({
            "run_label": run["label"], "objective": metadata["objective"],
            "pretraining_seed": int(metadata["seed"]), "device": metadata["device"],
            "completed_steps": int(metadata["completed_steps"]),
            "model_final_sha256": metadata["model_final_sha256"],
            "n_log_rows": len(logs), "sum_logged_wall_dt_s": elapsed,
            "mean_logged_steps_per_s": float(len(logs) / elapsed) if elapsed > 0 else "",
            "final_logged_total_loss": float(logs[-1]["total_loss"]),
            "final_logged_grad_norm": float(logs[-1]["grad_norm"]),
            "n_final_tensors_checked": run["n_final_tensors_checked"],
            "n_training_model_tensors_checked": run["n_training_model_tensors_checked"],
        })
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(out_dir / "pretraining_summary.csv", summary_rows)
    input_paths = [
        run["path"] / name
        for run in runs
        for name in ("metadata.json", "train_log.csv", "model_final.pt", "training_checkpoint.pt")
    ]
    report = {
        "status": "passed",
        "analysis_role": "smoke_validation" if args.allow_smoke else "retrospective_stage_c_pretraining_audit",
        "runs": [run["label"] for run in runs], "n_runs": len(runs),
        "objective_seed_identities": sorted([list(value) for value in objective_seeds]),
        "n_training_log_rows_checked": sum(len(run["logs"]) for run in runs),
        "n_final_tensors_matched_to_training_checkpoints": sum(run["n_final_tensors_checked"] for run in runs),
        "n_snapshot_hashes_checked": sum(run["n_snapshot_hashes"] for run in runs),
        "n_local_raw_data_hashes_checked_per_run": {
            run["label"]: run["n_local_data_hashes"] for run in runs
        },
        "matched_identities_except_objective_and_seed": True,
        "scope": "Mechanical pretraining validation only; no downstream scientific result is inferred",
        "input_sha256": {str(path): _sha256(path) for path in input_paths},
        "analysis_script_sha256": _sha256(Path(__file__).resolve()),
    }
    atomic_write_json(out_dir / "validation.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "input_sha256"}, indent=2))


if __name__ == "__main__":
    main()

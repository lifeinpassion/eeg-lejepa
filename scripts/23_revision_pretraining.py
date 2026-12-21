"""Run resumable Stage C SIGReg or masked-reconstruction pretraining."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from mne.datasets import eegbci
from rich.console import Console

from eeg_slm.data import (
    EEGTensorDataset,
    PreprocessingConfig,
    build_eegmmidb_pretraining_tensor,
)
from eeg_slm.eval.nested_deep import atomic_write_json
from eeg_slm.models import (
    EEGLeJEPA,
    EEGLeJEPAConfig,
    EEGMaskedPatchReconstruction,
)
from eeg_slm.training.logger import embedding_stats
from eeg_slm.training.schedules import cosine_with_warmup
from eeg_slm.training.supervised import NonFiniteTrainingError
from eeg_slm.utils.seeding import get_device, set_global_seed

console = Console()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OBJECTIVES = ("sigreg", "masked_reconstruction")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/revision_pretraining.yaml"
    )
    parser.add_argument("--objective", choices=OBJECTIVES, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--steps", type=int, help="Explicit smoke-test override only.")
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "musa"])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_hashes(config_path: Path) -> dict[str, str]:
    sources = sorted((PROJECT_ROOT / "src").rglob("*.py"))
    relative = ["scripts/23_revision_pretraining.py"] + [
        str(path.relative_to(PROJECT_ROOT)) for path in sources
    ]
    hashes = {path: _sha256(PROJECT_ROOT / path) for path in relative}
    hashes[str(config_path)] = _sha256(config_path)
    return hashes


def _preserve_code(out_dir: Path, config_path: Path) -> None:
    snapshot = out_dir / "code_snapshot"
    shutil.copytree(PROJECT_ROOT / "src", snapshot / "src")
    (snapshot / "scripts").mkdir()
    (snapshot / "configs").mkdir()
    shutil.copy2(Path(__file__).resolve(), snapshot / "scripts" / Path(__file__).name)
    shutil.copy2(config_path, snapshot / "configs" / config_path.name)


def _data_manifest(data_root: Path, subjects: list[int], runs: list[int]) -> list[dict[str, Any]]:
    manifest = []
    for subject in subjects:
        resolved = eegbci.load_data(
            subjects=[subject], runs=runs, path=str(data_root), update_path=False
        )
        for filename in resolved:
            path = Path(filename).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Required pretraining recording is missing: {path}")
            manifest.append(
                {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path)}
            )
    return manifest


def _atomic_torch_save(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary_name = handle.name
        torch.save(payload, temporary_name)
        os.replace(temporary_name, path)
    except BaseException:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write an empty training log.")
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


def _batch_indices(n_samples: int, n_steps: int, batch_size: int, seed: int) -> np.ndarray:
    if n_samples < batch_size:
        raise ValueError("The pretraining corpus is smaller than one batch.")
    rng = np.random.default_rng(seed + 991)
    batches = []
    while len(batches) < n_steps:
        permutation = rng.permutation(n_samples)
        for start in range(0, n_samples - batch_size + 1, batch_size):
            batches.append(permutation[start : start + batch_size])
            if len(batches) == n_steps:
                break
    return np.asarray(batches, dtype=np.int64)


def _validate_training_log_rows(
    log_rows: list[dict[str, Any]], start_step: int, log_every: int
) -> None:
    """Require exactly the scheduled log rows committed before a resume checkpoint."""
    if log_every <= 0:
        raise ValueError("The training log interval must be positive.")
    expected_steps = [step for step in range(start_step) if step % log_every == 0]
    try:
        actual_steps = [int(row["step"]) for row in log_rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Training log contains a missing or invalid step.") from exc
    if actual_steps != expected_steps:
        raise ValueError(
            "Training log rows do not exactly match the scheduled rows committed before "
            f"step {start_step}: expected {expected_steps}, found {actual_steps}."
        )


def _training_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    completed_steps: int,
) -> dict[str, Any]:
    return {
        "format": "stage_c_training_checkpoint_v1",
        "completed_steps": completed_steps,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "musa_rng_state_all": (
            torch.musa.get_rng_state_all()
            if hasattr(torch, "musa") and torch.musa.is_available()
            else []
        ),
    }


def _restore_rng(payload: dict[str, Any], device: str) -> None:
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    if device == "cuda":
        states = payload["cuda_rng_state_all"]
        if len(states) != torch.cuda.device_count():
            raise ValueError("Resume CUDA RNG-state count differs from the visible device count.")
        torch.cuda.set_rng_state_all(states)
    if device == "musa":
        states = payload.get("musa_rng_state_all", [])
        if len(states) != torch.musa.device_count():
            raise ValueError("Resume MUSA RNG-state count differs from the visible device count.")
        torch.musa.set_rng_state_all(states)


def _final_payload(
    model: torch.nn.Module,
    objective: str,
    seed: int,
    mask_ratio: float,
) -> dict[str, Any]:
    if objective == "sigreg":
        return model.state_dict()
    return {
        "format": "eeg_lejepa_encoder_only_v1",
        "objective": "masked_patch_reconstruction",
        "pretraining_seed": seed,
        "mask_ratio": mask_ratio,
        "encoder_config": asdict(model.cfg),
        "encoder_state_dict": model.encoder.state_dict(),
        "decoder_policy": "Decoder used only for pretraining and deliberately not retained.",
    }


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    raw = yaml.safe_load(config_path.read_text())
    training_raw = raw["training"]
    seed = int(args.seed if args.seed is not None else training_raw["seed"])
    subjects = args.subjects or [int(value) for value in raw["dataset"]["subjects"]]
    runs = [int(value) for value in raw["dataset"]["runs"]]
    steps = int(args.steps if args.steps is not None else training_raw["n_steps"])
    checkpoint_every = int(
        args.checkpoint_every
        if args.checkpoint_every is not None
        else training_raw["checkpoint_every"]
    )
    if (
        min(steps, checkpoint_every, seed) < 0
        or steps == 0
        or checkpoint_every == 0
        or int(training_raw["log_every"]) <= 0
    ):
        raise ValueError(
            "Steps, checkpoint interval, and log interval must be positive; the seed nonnegative."
        )
    if len(subjects) < 2 or len(set(subjects)) != len(subjects):
        raise ValueError("Pretraining requires at least two unique subjects.")
    is_smoke = subjects != raw["dataset"]["subjects"] or steps != int(training_raw["n_steps"])
    out_dir = args.out_dir.resolve()
    prior = None
    if args.resume:
        if not (out_dir / "metadata.json").is_file():
            raise FileNotFoundError("Resume requires an existing metadata.json.")
        prior = json.loads((out_dir / "metadata.json").read_text())
        if prior.get("status") == "complete":
            raise ValueError("Refusing to resume a complete pretraining run.")
    else:
        if out_dir.exists():
            raise FileExistsError(f"Output directory already exists: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=False)
        _preserve_code(out_dir, config_path)

    device = get_device(args.device or training_raw["device"])
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device == "musa":
        try:
            import torch_musa  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("MUSA requires the official torch_musa package.") from exc
        if not torch.musa.is_available():
            raise RuntimeError("MUSA was requested but is unavailable.")
    set_global_seed(seed, deterministic=False)
    data_root = Path(raw["paths"]["data_root"])
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    metadata: dict[str, Any] = {
        "status": "running",
        "protocol": "retrospective_stage_c_matched_pretraining",
        "analysis_role": "smoke_validation" if is_smoke else "retrospective_pretraining_evidence",
        "objective": args.objective,
        "seed": seed,
        "subjects": subjects,
        "runs": runs,
        "channel_subset": raw["dataset"]["channel_subset"],
        "preprocessing": raw["preprocessing"],
        "model_config": raw["model"],
        "training_config": {
            **training_raw,
            "seed": seed,
            "n_steps": steps,
            "checkpoint_every": checkpoint_every,
            "device": device,
        },
        "batch_order": "Precomputed shuffled epochs with incomplete final batches dropped.",
        "config_path": str(config_path),
        "command": sys.argv,
        "device": device,
        "python": sys.version,
        "torch_version": torch.__version__,
        "code_sha256": _code_hashes(config_path),
        "data_files": _data_manifest(data_root, subjects, runs),
        "completed_steps": 0,
        "resume_count": 0,
    }
    if prior is not None:
        identity = (
            "protocol",
            "analysis_role",
            "objective",
            "seed",
            "subjects",
            "runs",
            "channel_subset",
            "preprocessing",
            "model_config",
            "training_config",
            "device",
            "code_sha256",
            "data_files",
        )
        mismatches = [key for key in identity if prior.get(key) != metadata[key]]
        if mismatches:
            raise ValueError(f"Pretraining resume identity mismatch: {mismatches}")
        metadata["resume_count"] = int(prior.get("resume_count", 0)) + 1
    atomic_write_json(out_dir / "metadata.json", metadata)

    try:
        pp_raw = raw["preprocessing"]
        pp = PreprocessingConfig(
            bandpass_low_hz=pp_raw["bandpass_low_hz"],
            bandpass_high_hz=pp_raw["bandpass_high_hz"],
            notch_hz=pp_raw["notch_hz"],
            reference=pp_raw["reference"],
            resample_hz=pp_raw["resample_hz"],
            epoch_length_s=pp_raw["epoch_length_s"],
            epoch_overlap_s=pp_raw["epoch_overlap_s"],
        )
        subset = raw["dataset"]["channel_subset"]
        if isinstance(subset, str) and subset.lower() in ("bci-iv-2a", "bci_iv_2a"):
            from eeg_slm.data.bci_iv_2a import BCI_IV_2A_EEG_CHANNELS

            subset = list(BCI_IV_2A_EEG_CHANNELS)
        X = build_eegmmidb_pretraining_tensor(
            subjects=subjects,
            runs=runs,
            data_root=data_root,
            preprocessing=pp,
            to_microvolts=bool(pp_raw["to_microvolts"]),
            zscore=bool(pp_raw["zscore"]),
            channel_subset=subset,
        )
        dataset = EEGTensorDataset(X)
        indices = _batch_indices(len(dataset), steps, int(training_raw["batch_size"]), seed)
        model_cfg = EEGLeJEPAConfig.base()
        model_cfg.encoder.n_channels = dataset.n_channels
        model_cfg.encoder.patch_size = int(raw["model"]["patch_size"])
        model_cfg.sigreg_weight = float(raw["model"]["sigreg_weight"])
        model_cfg.sigreg_num_slices = int(raw["model"]["sigreg_num_slices"])
        if args.objective == "sigreg":
            model = EEGLeJEPA(model_cfg)
        else:
            model = EEGMaskedPatchReconstruction(
                model_cfg.encoder, mask_ratio=float(raw["model"]["mask_ratio"])
            )
        model.to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(training_raw["learning_rate"]),
            weight_decay=float(training_raw["weight_decay"]),
            betas=tuple(float(value) for value in training_raw["adam_betas"]),
        )
        scheduler = cosine_with_warmup(
            optimizer,
            n_warmup_steps=int(training_raw["warmup_steps"]),
            n_total_steps=steps,
            min_lr_ratio=float(training_raw["min_lr_ratio"]),
        )
        start_step = 0
        log_rows: list[dict[str, Any]] = []
        if prior is not None:
            checkpoint_path = out_dir / "training_checkpoint.pt"
            if not checkpoint_path.is_file():
                raise FileNotFoundError("Resume requires training_checkpoint.pt.")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if payload.get("format") != "stage_c_training_checkpoint_v1":
                raise ValueError("Unexpected pretraining checkpoint format.")
            start_step = int(payload["completed_steps"])
            if not 0 < start_step < steps or start_step != int(prior["completed_steps"]):
                raise ValueError("Checkpoint and metadata progress are inconsistent.")
            model.load_state_dict(payload["model_state"], strict=True)
            optimizer.load_state_dict(payload["optimizer_state"])
            for state in optimizer.state.values():
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to(device)
            scheduler.load_state_dict(payload["scheduler_state"])
            _restore_rng(payload, device)
            with (out_dir / "train_log.csv").open(newline="") as handle:
                log_rows = list(csv.DictReader(handle))
            _validate_training_log_rows(
                log_rows, start_step, int(training_raw["log_every"])
            )
        model.train()
        autocast = (
            torch.autocast(device_type=device, dtype=torch.bfloat16)
            if bool(training_raw["use_bf16"]) and device in ("cuda", "mps", "musa")
            else nullcontext()
        )
        last_time = time.perf_counter()
        for step in range(start_step, steps):
            batch_indices = torch.from_numpy(indices[step])
            batch = dataset.X[batch_indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                out = model(batch)
                loss = out["total_loss"]
            if not torch.isfinite(loss):
                raise NonFiniteTrainingError(f"Non-finite pretraining loss at step {step}.")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                int(training_raw["grad_clip"]),
                error_if_nonfinite=True,
                foreach=False if device == "musa" else None,
            )
            optimizer.step()
            scheduler.step()
            if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                raise NonFiniteTrainingError(f"Non-finite pretraining parameter at step {step}.")
            completed = step + 1
            if step % int(training_raw["log_every"]) == 0 or completed == steps:
                now = time.perf_counter()
                row: dict[str, Any] = {
                    "step": step,
                    "lr": optimizer.param_groups[0]["lr"],
                    "total_loss": float(loss.detach().cpu()),
                    "grad_norm": float(grad_norm.detach().cpu()),
                    "wall_dt_s": now - last_time,
                    **embedding_stats(out["embeddings"]),
                }
                if args.objective == "sigreg":
                    row["pred_loss"] = float(out["pred_loss"].detach().cpu())
                    row["sigreg_loss"] = float(out["sigreg_loss"].detach().cpu())
                else:
                    row["reconstruction_loss"] = float(
                        out["reconstruction_loss"].detach().cpu()
                    )
                log_rows.append(row)
                last_time = now
                console.print(
                    f"{args.objective} seed={seed} step={completed}/{steps} "
                    f"loss={row['total_loss']:.6f}"
                )
            if completed % checkpoint_every == 0 or completed == steps:
                _atomic_torch_save(
                    out_dir / "training_checkpoint.pt",
                    _training_checkpoint(model, optimizer, scheduler, completed),
                )
                _atomic_csv(out_dir / "train_log.csv", log_rows)
                metadata["completed_steps"] = completed
                atomic_write_json(out_dir / "metadata.json", metadata)
        _atomic_torch_save(
            out_dir / "model_final.pt",
            _final_payload(model, args.objective, seed, float(raw["model"]["mask_ratio"])),
        )
        metadata["status"] = "complete"
        metadata["completed_steps"] = steps
        metadata["model_final_sha256"] = _sha256(out_dir / "model_final.pt")
        metadata["n_log_rows"] = len(log_rows)
        metadata.pop("error", None)
        atomic_write_json(out_dir / "metadata.json", metadata)
        console.print(f"[green]Completed {args.objective} seed {seed}: {out_dir}[/green]")
    except BaseException as exc:
        metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        atomic_write_json(out_dir / "metadata.json", metadata)
        raise


if __name__ == "__main__":
    main()

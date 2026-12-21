"""Accept or reject an MTT/MUSA host before launching any frozen Stage C run."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from eeg_slm.eval.nested_deep import atomic_write_json
from eeg_slm.models import (
    EEGClassifier,
    EEGClassifierConfig,
    EEGLeJEPA,
    EEGLeJEPAConfig,
    EEGMaskedPatchReconstruction,
    EEGNet,
    EEGNetConfig,
    ShallowConvNet,
    ShallowConvNetConfig,
    load_eeg_lejepa_checkpoint,
)
from eeg_slm.models.public_cbramod import (
    extract_public_cbramod_features,
    load_public_cbramod,
)
from eeg_slm.utils.seeding import set_global_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--benchmark-steps", type=int, default=5)
    parser.add_argument(
        "--reference-ckpt",
        type=Path,
        default=PROJECT_ROOT / "runs/clean-s51-100-10k/model_final.pt",
    )
    parser.add_argument(
        "--cbramod-ckpt",
        type=Path,
        default=PROJECT_ROOT / "checkpoints/public/cbramod/pretrained_weights.pth",
    )
    return parser.parse_args()


def _synchronize() -> None:
    torch.musa.synchronize()


def _validate_sorted_permutation(
    source: torch.Tensor, sorted_values: torch.Tensor, sorted_indices: torch.Tensor
) -> None:
    """Require exact values and a valid permutation without imposing arbitrary tie order."""
    expected_values = torch.sort(source, dim=1).values
    if not torch.equal(sorted_values, expected_values):
        raise RuntimeError("MUSA torch.sort values differ from the CPU result.")
    if sorted_indices.shape != source.shape or sorted_indices.dtype != torch.int64:
        raise RuntimeError("MUSA torch.sort returned invalid index metadata.")
    if not torch.equal(torch.gather(source, 1, sorted_indices), sorted_values):
        raise RuntimeError("MUSA torch.sort indices do not reconstruct the sorted values.")
    expected_indices = torch.arange(source.shape[1]).expand(source.shape[0], -1)
    if not torch.equal(torch.sort(sorted_indices, dim=1).values, expected_indices):
        raise RuntimeError("MUSA torch.sort indices are not a row-wise permutation.")


def _exercise(
    name: str,
    model: nn.Module,
    *,
    batch_size: int,
    steps: int,
    bf16: bool,
    seed: int,
) -> dict[str, Any]:
    """Run actual forward/backward, clipping, and AdamW updates on MUSA."""
    if steps <= 0 or batch_size <= 0:
        raise ValueError("Exercise steps and batch size must be positive.")
    set_global_seed(seed, deterministic=False)
    model.to("musa")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    generator = torch.Generator().manual_seed(seed + 17)
    labels = torch.arange(batch_size) % 2
    losses = []
    grad_norms = []
    started = time.perf_counter()
    for _ in range(steps):
        batch = torch.randn(
            batch_size, 64, 800, generator=generator, dtype=torch.float32
        ).to("musa")
        target = labels.to("musa")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("musa", dtype=torch.bfloat16, enabled=bf16):
            output = model(batch)
            if isinstance(output, dict):
                loss = output["total_loss"]
            else:
                loss = nn.functional.cross_entropy(output, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{name}: non-finite MUSA loss.")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"{name}: non-finite MUSA gradient norm.")
        optimizer.step()
        _synchronize()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise RuntimeError(f"{name}: non-finite MUSA parameter after AdamW.")
        losses.append(float(loss.detach().cpu()))
        grad_norms.append(float(grad_norm.detach().cpu()))
    elapsed = time.perf_counter() - started
    return {
        "status": "passed",
        "batch_size": batch_size,
        "steps": steps,
        "precision": "BF16 autocast with FP32 master weights" if bf16 else "FP32",
        "losses": losses,
        "grad_norms": grad_norms,
        "elapsed_s": elapsed,
        "steps_per_second": steps / elapsed,
        "note": "Mechanical acceptance benchmark, not scientific evidence or a full-run ETA.",
    }


def main() -> None:
    args = parse_args()
    if args.benchmark_steps <= 0:
        raise ValueError("--benchmark-steps must be positive.")
    report_path = args.out_report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "status": "running",
        "purpose": "MUSA acceptance only; no outer-test metrics and no scientific protocol changes.",
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "command": sys.argv,
        "checks": {},
    }
    atomic_write_json(report_path, report)
    try:
        import torch_musa

        if not torch.musa.is_available():
            raise RuntimeError("torch_musa imported but no MUSA device is available.")
        report["torch_musa_version"] = getattr(torch_musa, "__version__", "unknown")
        report["device_count"] = torch.musa.device_count()
        report["device_name"] = torch.musa.get_device_name(0)
        torch.musa.set_device(0)

        source = torch.randn(257, 1025, generator=torch.Generator().manual_seed(7100))
        sorted_values, sorted_indices = torch.sort(source.to("musa"), dim=1)
        _validate_sorted_permutation(source, sorted_values.cpu(), sorted_indices.cpu())
        report["checks"]["torch_sort"] = {
            "status": "passed",
            "shape": list(source.shape),
            "criterion": (
                "Exact sorted values and valid row-wise permutation; tie order is not constrained."
            ),
        }
        atomic_write_json(report_path, report)

        encoder_cfg = EEGLeJEPAConfig.base().encoder
        downstream = {
            "supervised_jepa_random": EEGClassifier(
                EEGClassifierConfig(encoder=encoder_cfg, n_classes=2)
            ),
            "eegnet": EEGNet(EEGNetConfig(n_channels=64, n_times=800)),
            "shallow_convnet": ShallowConvNet(
                ShallowConvNetConfig(n_channels=64, n_times=800)
            ),
        }
        reference = load_eeg_lejepa_checkpoint(args.reference_ckpt, expected_channels=64)
        pretrained = EEGClassifier(EEGClassifierConfig(encoder=encoder_cfg, n_classes=2))
        pretrained.encoder.load_state_dict(reference.encoder.state_dict(), strict=True)
        downstream["supervised_jepa_pretrained"] = pretrained
        for index, (name, model) in enumerate(downstream.items()):
            report["checks"][name] = _exercise(
                name, model, batch_size=2, steps=2, bf16=False, seed=7100 + index
            )
            atomic_write_json(report_path, report)

        cfg = EEGLeJEPAConfig.base()
        pretraining = {
            "sigreg_bf16": EEGLeJEPA(cfg),
            "masked_reconstruction_bf16": EEGMaskedPatchReconstruction(
                cfg.encoder, mask_ratio=0.25
            ),
        }
        for index, (name, model) in enumerate(pretraining.items()):
            report["checks"][name] = _exercise(
                name,
                model,
                batch_size=64,
                steps=args.benchmark_steps,
                bf16=True,
                seed=7200 + index,
            )
            atomic_write_json(report_path, report)

        cbramod, provenance = load_public_cbramod(args.cbramod_ckpt, expected_channels=64)
        cbramod.to("musa")
        generator = torch.Generator().manual_seed(7300)
        public_input = torch.randn(2, 64, 800, generator=generator).numpy()
        features = extract_public_cbramod_features(
            cbramod, public_input, device="musa", batch_size=2
        )
        report["checks"]["cbramod_frozen_fp32"] = {
            "status": "passed",
            "feature_shape": list(features.shape),
            "checkpoint_sha256": provenance["checkpoint_sha256"],
            "note": "Frozen public-baseline forward path; backward is intentionally not used.",
        }
        report["status"] = "passed"
        report["acceptance"] = (
            "Required local MUSA operator and model paths passed. Full pytest, CLI smoke, "
            "and exact interruption/resume validation are still required before full runs."
        )
        atomic_write_json(report_path, report)
        print(json.dumps(report, indent=2))
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["acceptance"] = "Reject this host for frozen Stage C runs until the failure is resolved."
        atomic_write_json(report_path, report)
        raise


if __name__ == "__main__":
    main()

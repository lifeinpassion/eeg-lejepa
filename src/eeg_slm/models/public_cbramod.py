"""Validated loader and frozen feature extraction for the authors' CBraMod checkpoint."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CBRAMOD_SOURCE_COMMIT = "b9e961003214326972c567eff390e75b0287e32a"
CBRAMOD_CHECKPOINT_SHA256 = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
CBRAMOD_SOURCE_ROOT = (
    PROJECT_ROOT
    / "third_party"
    / "CBraMod"
    / f"CBraMod-{CBRAMOD_SOURCE_COMMIT}"
)
CBRAMOD_HF_REVISION = "500543c7e30bda1b22bfd51a49301b238dee21fd"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _official_cbramod_class() -> type[torch.nn.Module]:
    """Import the pinned authors' source without copying or altering its mathematics."""
    source_file = CBRAMOD_SOURCE_ROOT / "models" / "cbramod.py"
    transformer_file = CBRAMOD_SOURCE_ROOT / "models" / "criss_cross_transformer.py"
    if not source_file.is_file() or not transformer_file.is_file():
        raise FileNotFoundError(
            f"The pinned CBraMod source is incomplete under {CBRAMOD_SOURCE_ROOT}."
        )
    source_root = str(CBRAMOD_SOURCE_ROOT)
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    module = importlib.import_module("models.cbramod")
    if Path(module.__file__).resolve() != source_file.resolve():
        raise ImportError(
            f"CBraMod resolved to an unexpected source file: {module.__file__}."
        )
    return module.CBraMod


def load_public_cbramod(
    checkpoint_path: str | Path, *, expected_channels: int = 64
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Strictly load and freeze the official checkpoint after verifying its identity."""
    if expected_channels <= 0:
        raise ValueError("expected_channels must be positive.")
    checkpoint = Path(checkpoint_path).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"CBraMod checkpoint is missing: {checkpoint}")
    checkpoint_hash = _sha256(checkpoint)
    if checkpoint_hash != CBRAMOD_CHECKPOINT_SHA256:
        raise ValueError(
            "CBraMod checkpoint SHA-256 mismatch: "
            f"expected {CBRAMOD_CHECKPOINT_SHA256}, found {checkpoint_hash}."
        )
    model_class = _official_cbramod_class()
    model = model_class(
        in_dim=200,
        out_dim=200,
        d_model=200,
        dim_feedforward=800,
        seq_len=30,
        n_layer=12,
        nhead=8,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("The CBraMod checkpoint is not a state dictionary.")
    model.load_state_dict(state, strict=True)
    model.eval()
    model.requires_grad_(False)
    provenance = {
        "model": "CBraMod",
        "source_repository": "https://github.com/wjq-learning/CBraMod",
        "source_commit": CBRAMOD_SOURCE_COMMIT,
        "source_root": str(CBRAMOD_SOURCE_ROOT),
        "source_license": "MIT",
        "weights_repository": "https://huggingface.co/weighting666/CBraMod",
        "weights_revision": CBRAMOD_HF_REVISION,
        "weights_license": "Apache-2.0",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "expected_channels": expected_channels,
        "pretraining_corpus": "Temple University Hospital EEG Corpus (TUEG)",
        "evaluation_corpus_overlap": (
            "No EEGMMIDB overlap is documented: the authors list TUEG as the sole "
            "pretraining corpus. This is dataset-level provenance evidence, not a "
            "claim of independently audited recording-level exclusion."
        ),
        "num_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "precision": "float32",
        "trainable_parameters": int(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        ),
    }
    return model, provenance


@torch.no_grad()
def extract_public_cbramod_features(
    model: torch.nn.Module,
    X: np.ndarray,
    *,
    device: str,
    batch_size: int,
) -> np.ndarray:
    """Return the mean of contextual channel-time tokens before reconstruction projection.

    Input X is in microvolts with shape (epochs, channels, 800). The documented
    pretraining unit is 100 microvolts, so the model receives X / 100. The four
    one-second patches are contextualized jointly with all available channels.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    array = np.asarray(X, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] != 800:
        raise ValueError(f"CBraMod requires (epochs, channels, 800), got {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError("CBraMod input contains non-finite values.")
    model.eval()
    outputs = []
    for start in range(0, len(array), batch_size):
        batch = torch.from_numpy(array[start : start + batch_size]).to(device=device)
        batch = (batch / 100.0).reshape(batch.shape[0], batch.shape[1], 4, 200)
        patch_embeddings = model.patch_embedding(batch, None)
        contextual = model.encoder(patch_embeddings)
        if contextual.ndim != 4 or contextual.shape[-1] != 200:
            raise ValueError(f"Unexpected CBraMod contextual shape: {contextual.shape}.")
        pooled = contextual.mean(dim=(1, 2))
        if not torch.isfinite(pooled).all():
            raise ValueError("CBraMod produced non-finite features.")
        outputs.append(pooled.float().cpu().numpy())
    features = np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
    if features.shape != (len(array), 200) or not np.isfinite(features).all():
        raise ValueError(f"Invalid CBraMod feature matrix: {features.shape}.")
    return features

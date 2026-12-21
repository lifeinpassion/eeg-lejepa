"""Strict checkpoint loading and architecture-matched random controls."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import torch

from eeg_slm.models.encoder import EncoderConfig
from eeg_slm.models.jepa import EEGLeJEPA, EEGLeJEPAConfig


def infer_eeg_lejepa_config(state: dict[str, Any]) -> EEGLeJEPAConfig:
    """Infer one of the original base/large architectures from tensor shapes.

    The recovered checkpoints do not contain their training configuration. This
    loader intentionally supports only the two known architecture families and
    relies on strict state loading to reject any inconsistent reconstruction.
    """
    key = "encoder.patch_embed.weight"
    if key not in state or state[key].ndim != 3:
        raise ValueError(f"Checkpoint does not contain a valid {key} tensor.")
    patch_shape = state[key].shape
    embed_dim, n_channels, patch_size = map(int, patch_shape)

    mlp_indices = []
    predictor_indices = []
    for name in state:
        match = re.fullmatch(r"encoder\.per_patch_mlp\.net\.(\d+)\.weight", name)
        if match and state[name].ndim == 1:  # LayerNorm weights; linear weights are 2-D.
            mlp_indices.append(int(match.group(1)))
        match = re.fullmatch(r"predictor\.blocks\.(\d+)\..*", name)
        if match:
            predictor_indices.append(int(match.group(1)))
    mlp_depth = len(mlp_indices)
    predictor_depth = max(predictor_indices) + 1 if predictor_indices else 0

    if embed_dim == 192 and mlp_depth == 2 and predictor_depth == 4:
        cfg = EEGLeJEPAConfig.base()
        family = "base"
    elif embed_dim == 256 and mlp_depth == 3 and predictor_depth == 6:
        cfg = EEGLeJEPAConfig.large()
        family = "large"
    else:
        raise ValueError(
            "Unsupported checkpoint architecture: "
            f"embed_dim={embed_dim}, encoder_mlp_depth={mlp_depth}, "
            f"predictor_depth={predictor_depth}."
        )
    if cfg.encoder.embed_dim != embed_dim:
        raise ValueError(f"Inconsistent {family} checkpoint embedding width.")
    cfg.encoder.n_channels = n_channels
    cfg.encoder.patch_size = patch_size
    return cfg


def load_eeg_lejepa_checkpoint(
    path: str | Path,
    expected_channels: int | None = None,
    map_location: str = "cpu",
) -> EEGLeJEPA:
    """Load a full JEPA or validated encoder-only checkpoint.

    Encoder-only checkpoints reconstruct a disposable predictor solely to preserve
    the existing downstream interface; its weights are not pretrained or evaluated.
    """
    path = Path(path)
    state = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {path} does not contain a state dictionary.")
    if state.get("format") == "eeg_lejepa_encoder_only_v1":
        if state.get("objective") != "masked_patch_reconstruction":
            raise ValueError("Unsupported encoder-only pretraining objective.")
        encoder_cfg = EncoderConfig(**state["encoder_config"])
        if expected_channels is not None and encoder_cfg.n_channels != expected_channels:
            raise ValueError(
                f"Checkpoint {path} expects {encoder_cfg.n_channels} input channels, "
                f"but the dataset has {expected_channels}."
            )
        cfg = EEGLeJEPAConfig(encoder=encoder_cfg)
        model = EEGLeJEPA(cfg)
        model.encoder.load_state_dict(state["encoder_state_dict"], strict=True)
        model.pretraining_metadata = {
            key: value
            for key, value in state.items()
            if key not in ("encoder_state_dict", "encoder_config")
        }
        model.eval()
        return model
    cfg = infer_eeg_lejepa_config(state)
    if expected_channels is not None and cfg.encoder.n_channels != expected_channels:
        raise ValueError(
            f"Checkpoint {path} expects {cfg.encoder.n_channels} input channels, "
            f"but the dataset has {expected_channels}."
        )
    model = EEGLeJEPA(cfg)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def build_matched_random_control(
    reference: EEGLeJEPA,
    seed: int,
) -> EEGLeJEPA:
    """Construct a fresh random model with exactly the reference architecture."""
    cfg = copy.deepcopy(reference.cfg)
    # Model construction is CPU-based; fork_rng avoids perturbing caller RNG state.
    with torch.random.fork_rng(devices=()):
        torch.manual_seed(seed)
        model = EEGLeJEPA(cfg)
    model.eval()
    return model

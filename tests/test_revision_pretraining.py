"""Regression tests for Stage C matched pretraining utilities."""

from __future__ import annotations

import importlib.util
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from eeg_slm.models import (
    EEGLeJEPAConfig,
    EEGMaskedPatchReconstruction,
    load_eeg_lejepa_checkpoint,
)


def _runner():
    path = Path(__file__).resolve().parents[1] / "scripts/23_revision_pretraining.py"
    spec = importlib.util.spec_from_file_location("revision_pretraining", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_masked_reconstruction_has_exact_mask_and_finite_gradients() -> None:
    torch.manual_seed(7)
    cfg = EEGLeJEPAConfig.base().encoder
    model = EEGMaskedPatchReconstruction(cfg, mask_ratio=0.25)
    x = torch.randn(3, 64, 800)
    out = model(x)
    assert out["mask"].shape == (3, 20)
    assert out["mask"].sum(dim=1).tolist() == [5, 5, 5]
    assert out["reconstruction"].shape == (3, 64, 20, 40)
    assert torch.isfinite(out["total_loss"])
    out["total_loss"].backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_precomputed_batch_order_is_deterministic_and_drops_partial_epochs() -> None:
    runner = _runner()
    first = runner._batch_indices(10, 8, 4, 42)
    second = runner._batch_indices(10, 8, 4, 42)
    other = runner._batch_indices(10, 8, 4, 4201)
    assert first.shape == (8, 4)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    for epoch in range(4):
        block = first[epoch * 2 : (epoch + 1) * 2].ravel()
        assert len(np.unique(block)) == 8


def test_sparse_training_log_resume_validation_is_exact() -> None:
    runner = _runner()
    runner._validate_training_log_rows([{"step": "0"}], start_step=2, log_every=10)
    runner._validate_training_log_rows(
        [{"step": "0"}, {"step": "10"}], start_step=11, log_every=10
    )
    for rows in (
        [],
        [{"step": "0"}, {"step": "1"}],
        [{"step": "0"}, {"step": "2"}],
        [{"step": "1"}],
    ):
        with pytest.raises(ValueError, match="scheduled rows"):
            runner._validate_training_log_rows(rows, start_step=2, log_every=10)


def test_encoder_only_checkpoint_round_trip(tmp_path) -> None:
    torch.manual_seed(11)
    cfg = EEGLeJEPAConfig.base().encoder
    model = EEGMaskedPatchReconstruction(cfg)
    model.eval()
    payload = {
        "format": "eeg_lejepa_encoder_only_v1",
        "objective": "masked_patch_reconstruction",
        "pretraining_seed": 42,
        "mask_ratio": 0.25,
        "encoder_config": asdict(cfg),
        "encoder_state_dict": model.encoder.state_dict(),
        "decoder_policy": "Decoder discarded.",
    }
    path = tmp_path / "encoder.pt"
    torch.save(payload, path)
    loaded = load_eeg_lejepa_checkpoint(path, expected_channels=64)
    assert loaded.pretraining_metadata["objective"] == "masked_patch_reconstruction"
    assert all(
        torch.equal(value, model.encoder.state_dict()[key])
        for key, value in loaded.encoder.state_dict().items()
    )
    with torch.no_grad():
        assert torch.equal(loaded.encoder(x := torch.randn(2, 64, 800)), model.encoder(x))

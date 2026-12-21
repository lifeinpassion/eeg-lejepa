"""Regression tests for the pinned public CBraMod comparator."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from eeg_slm.models.public_cbramod import (
    CBRAMOD_CHECKPOINT_SHA256,
    CBRAMOD_SOURCE_COMMIT,
    extract_public_cbramod_features,
    load_public_cbramod,
)

PROJECT = Path(__file__).resolve().parents[1]
CHECKPOINT = PROJECT / "checkpoints/public/cbramod/pretrained_weights.pth"


def _runner():
    path = PROJECT / "scripts/24_revision_public_cbramod.py"
    spec = importlib.util.spec_from_file_location("revision_public_cbramod", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resume_identity_uses_json_canonicalization() -> None:
    runner = _runner()
    metadata = {"probe_config": {"c_grid": (0.001, 0.01), "max_iter": 5000}}
    prior = {"probe_config": {"c_grid": [0.001, 0.01], "max_iter": 5000}}
    assert runner._resume_identity_mismatches(prior, metadata, ("probe_config",)) == []
    prior["probe_config"]["c_grid"][0] = 0.0001
    assert runner._resume_identity_mismatches(prior, metadata, ("probe_config",)) == [
        "probe_config"
    ]


def test_official_checkpoint_loads_and_matches_manual_contextual_pooling() -> None:
    model, provenance = load_public_cbramod(CHECKPOINT)
    assert provenance["checkpoint_sha256"] == CBRAMOD_CHECKPOINT_SHA256
    assert provenance["source_commit"] == CBRAMOD_SOURCE_COMMIT
    assert provenance["trainable_parameters"] == 0
    assert not model.training
    rng = np.random.default_rng(7)
    X = rng.normal(size=(2, 64, 800)).astype(np.float32)
    features = extract_public_cbramod_features(model, X, device="cpu", batch_size=1)
    assert features.shape == (2, 200)
    assert np.isfinite(features).all()
    with torch.no_grad():
        batch = torch.from_numpy(X[:1] / 100.0).reshape(1, 64, 4, 200)
        expected = model.encoder(model.patch_embedding(batch, None)).mean(dim=(1, 2))
    np.testing.assert_allclose(features[:1], expected.numpy(), rtol=0, atol=0)


def test_public_cbramod_rejects_wrong_checkpoint_and_input(tmp_path) -> None:
    wrong = tmp_path / "wrong.pth"
    wrong.write_bytes(b"not the official checkpoint")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_public_cbramod(wrong)
    model, _ = load_public_cbramod(CHECKPOINT)
    with pytest.raises(ValueError, match="requires"):
        extract_public_cbramod_features(
            model, np.zeros((1, 64, 400), dtype=np.float32), device="cpu", batch_size=1
        )
    with pytest.raises(ValueError, match="non-finite"):
        extract_public_cbramod_features(
            model, np.full((1, 64, 800), np.nan, dtype=np.float32), device="cpu", batch_size=1
        )

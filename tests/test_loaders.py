"""Smoke tests for the data layer.

These tests are intentionally minimal — they verify the modules import cleanly
and configs parse without errors. Network-dependent tests (actual download)
are gated behind an environment variable so CI runs are fast.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml


def test_package_imports() -> None:
    import eeg_slm  # noqa: F401
    from eeg_slm import data  # noqa: F401
    from eeg_slm.data import loaders, preprocessing  # noqa: F401
    from eeg_slm.utils import seeding  # noqa: F401


def test_default_config_parses() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    assert "dataset" in cfg
    assert cfg["dataset"]["name"] == "eegmmidb"
    assert isinstance(cfg["dataset"]["subjects"], list)


def test_preprocessing_config_defaults() -> None:
    from eeg_slm.data.preprocessing import PreprocessingConfig

    pc = PreprocessingConfig()
    assert pc.bandpass_low_hz < pc.bandpass_high_hz
    assert pc.epoch_length_s > 0


def test_seeding_works_without_torch_or_numpy() -> None:
    from eeg_slm.utils.seeding import set_global_seed

    # Should not raise even if optional libraries are missing
    set_global_seed(42, deterministic=False)


def test_eegbci_local_path_never_prompts_or_updates_global_config(
    monkeypatch, tmp_path: Path
) -> None:
    import mne
    import numpy as np

    from eeg_slm.data import loaders

    calls = []

    def fake_load_data(*args, **kwargs):
        calls.append(kwargs)
        return ["local.edf"]

    info = mne.create_info(["Fc5.", "Fc6."], sfreq=160, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((2, 160)), info, verbose="ERROR")
    monkeypatch.setattr(loaders.eegbci, "load_data", fake_load_data)
    monkeypatch.setattr(
        loaders.mne.io, "read_raw_edf", lambda *args, **kwargs: raw.copy()
    )
    loader = loaders.EEGMMIDBLoader(data_root=tmp_path / "raw")
    loader.download_subjects(subjects=[1], runs=[4])
    loaded = loader.load_raw(subject=1, runs=[4])
    assert len(calls) == 2
    assert all(call["update_path"] is False for call in calls)
    assert loaded.info["nchan"] == 2


@pytest.mark.skipif(
    os.environ.get("EEG_SLM_RUN_NETWORK_TESTS") != "1",
    reason="Network test (download); set EEG_SLM_RUN_NETWORK_TESTS=1 to enable",
)
def test_download_one_subject(tmp_path: Path) -> None:
    """Actual download of one (subject, run) pair. Slow; gated by env var."""
    from eeg_slm.data.loaders import EEGMMIDBLoader

    loader = EEGMMIDBLoader(data_root=tmp_path / "raw")
    loader.download_subjects(subjects=[1], runs=[3])
    raw = loader.load_raw(subject=1, runs=[3])
    assert raw.info["nchan"] >= 32

"""Reproducibility helpers."""

from __future__ import annotations

import os
import random


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Set seeds across Python, NumPy, and PyTorch.

    Parameters
    ----------
    seed
        Integer seed to set.
    deterministic
        If True, force deterministic algorithms in PyTorch where possible.
        Default is False because on MPS this triggers CPU fallbacks for
        ops like sort and SDPA, which can slow forward passes by 10-100x.
        Set to True explicitly when you need bit-exact reproducibility for
        debugging (and accept the speed cost).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            import torch_musa  # noqa: F401

            if torch.musa.is_available():
                torch.musa.manual_seed_all(seed)
        except (ImportError, AttributeError):
            pass
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def get_device(prefer: str = "auto") -> str:
    """Return the best available device string.

    Parameters
    ----------
    prefer
        One of "auto", "cuda", "musa", "mps", "cpu". "auto" picks
        the first available in the order cuda > musa > mps > cpu.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for device detection.") from exc

    if prefer != "auto":
        return prefer

    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_musa  # noqa: F401

        if torch.musa.is_available():
            return "musa"
    except (ImportError, AttributeError):
        pass
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

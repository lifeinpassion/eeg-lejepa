"""Host-independent tests for strict MUSA acceptance predicates."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "musa_acceptance", PROJECT / "scripts/25_musa_acceptance.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_sorted_permutation_accepts_valid_tie_reordering() -> None:
    source = torch.tensor([[2.0, 1.0, 1.0, 3.0]])
    values = torch.tensor([[1.0, 1.0, 2.0, 3.0]])
    indices = torch.tensor([[2, 1, 0, 3]])
    MODULE._validate_sorted_permutation(source, values, indices)


def test_sorted_permutation_rejects_wrong_values_or_indices() -> None:
    source = torch.tensor([[2.0, 1.0, 1.0, 3.0]])
    values = torch.tensor([[1.0, 1.0, 2.0, 3.0]])
    indices = torch.tensor([[1, 2, 0, 3]])
    with pytest.raises(RuntimeError, match="values differ"):
        MODULE._validate_sorted_permutation(source, torch.tensor([[1.0, 1.0, 2.0, 4.0]]), indices)
    with pytest.raises(RuntimeError, match="not a row-wise permutation"):
        MODULE._validate_sorted_permutation(source, values, torch.tensor([[1, 1, 0, 3]]))
    with pytest.raises(RuntimeError, match="do not reconstruct"):
        MODULE._validate_sorted_permutation(source, values, torch.tensor([[0, 1, 2, 3]]))

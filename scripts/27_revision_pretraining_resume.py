"""Validate exact real-data pretraining interruption/resume on a selected accelerator."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from eeg_slm.eval.nested_deep import atomic_write_json

PROJECT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT / "scripts/23_revision_pretraining.py"
SPEC = importlib.util.spec_from_file_location("revision_pretraining", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module=runner)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "musa"], required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def arguments(objective: str, out_dir: Path, device: str) -> list[str]:
    return [
        str(RUNNER_PATH),
        "--objective",
        objective,
        "--seed",
        "4201",
        "--subjects",
        "51",
        "52",
        "--steps",
        "4",
        "--checkpoint-every",
        "2",
        "--device",
        device,
        "--out-dir",
        str(out_dir),
    ]


def interrupt_after_step_two(objective: str, out_dir: Path, device: str) -> dict[str, Any]:
    """Interrupt only after the complete step-two durable state is committed."""
    sys.argv = [str(RUNNER_PATH), *arguments(objective, out_dir, device)[1:]]
    original_atomic_write_json = runner.atomic_write_json

    def interrupting_write(path: Path, payload: dict[str, Any]) -> None:
        original_atomic_write_json(path, payload)
        if (
            Path(path).name == "metadata.json"
            and payload.get("status") == "running"
            and payload.get("completed_steps") == 2
        ):
            raise KeyboardInterrupt

    runner.atomic_write_json = interrupting_write
    try:
        runner.main()
    except KeyboardInterrupt:
        pass
    finally:
        runner.atomic_write_json = original_atomic_write_json
    metadata = json.loads((out_dir / "metadata.json").read_text())
    if metadata["status"] != "interrupted" or metadata["completed_steps"] != 2:
        raise AssertionError(metadata)
    if not (out_dir / "training_checkpoint.pt").is_file():
        raise FileNotFoundError("Interrupted run lacks its training checkpoint.")
    if not (out_dir / "train_log.csv").is_file():
        raise FileNotFoundError("Interrupted run lacks its committed training log.")
    return metadata


def compare_exact(reference: Any, resumed: Any, path: str, differences: list[str]) -> int:
    if isinstance(reference, torch.Tensor) or isinstance(resumed, torch.Tensor):
        if not isinstance(reference, torch.Tensor) or not isinstance(resumed, torch.Tensor):
            differences.append(f"{path}: tensor/type mismatch")
        elif reference.dtype != resumed.dtype or reference.shape != resumed.shape:
            differences.append(f"{path}: tensor dtype/shape mismatch")
        elif not torch.equal(reference, resumed):
            differences.append(f"{path}: tensor values differ")
        return 1
    if isinstance(reference, dict) or isinstance(resumed, dict):
        if not isinstance(reference, dict) or not isinstance(resumed, dict):
            differences.append(f"{path}: dictionary/type mismatch")
            return 0
        count = 0
        if reference.keys() != resumed.keys():
            differences.append(f"{path}: dictionary keys differ")
        for key in reference.keys() & resumed.keys():
            count += compare_exact(reference[key], resumed[key], f"{path}.{key}", differences)
        return count
    if isinstance(reference, (list, tuple)) or isinstance(resumed, (list, tuple)):
        if type(reference) is not type(resumed) or len(reference) != len(resumed):
            differences.append(f"{path}: sequence type/length mismatch")
            return 0
        return sum(
            compare_exact(left, right, f"{path}[{index}]", differences)
            for index, (left, right) in enumerate(zip(reference, resumed, strict=True))
        )
    if reference != resumed:
        differences.append(f"{path}: {reference!r} != {resumed!r}")
    return 0


def comparable_log(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.pop("wall_dt_s", None)
    return rows


def main() -> None:
    args = parse_args()
    prefix = args.out_prefix.resolve()
    report_path = args.report.resolve()
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite {report_path}")
    report: dict[str, Any] = {
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "validation": (
            "Real post-commit KeyboardInterrupt and CLI resume versus fresh uninterrupted "
            "four-step real-data controls on the same accelerator and code identity."
        ),
        "device": args.device,
        "objectives": {},
    }
    atomic_write_json(report_path, report)
    for objective in ("sigreg", "masked_reconstruction"):
        reference_dir = Path(f"{prefix}_{objective}_control")
        resumed_dir = Path(f"{prefix}_{objective}_resumed")
        if reference_dir.exists() or resumed_dir.exists():
            raise FileExistsError(f"Refusing to reuse {reference_dir} or {resumed_dir}")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT / "src")
        subprocess.run(
            [sys.executable, *arguments(objective, reference_dir, args.device)],
            cwd=PROJECT,
            env=environment,
            check=True,
        )
        interrupted_metadata = interrupt_after_step_two(objective, resumed_dir, args.device)
        subprocess.run(
            [sys.executable, *arguments(objective, resumed_dir, args.device), "--resume"],
            cwd=PROJECT,
            env=environment,
            check=True,
        )
        reference_metadata = json.loads((reference_dir / "metadata.json").read_text())
        resumed_metadata = json.loads((resumed_dir / "metadata.json").read_text())
        if reference_metadata["status"] != "complete" or resumed_metadata["status"] != "complete":
            raise AssertionError("A resume-validation run did not complete.")
        if resumed_metadata["resume_count"] != 1:
            raise AssertionError("Unexpected resume count.")
        differences: list[str] = []
        final_tensor_count = compare_exact(
            torch.load(reference_dir / "model_final.pt", map_location="cpu", weights_only=True),
            torch.load(resumed_dir / "model_final.pt", map_location="cpu", weights_only=True),
            "model_final",
            differences,
        )
        training_tensor_count = compare_exact(
            torch.load(
                reference_dir / "training_checkpoint.pt", map_location="cpu", weights_only=True
            ),
            torch.load(resumed_dir / "training_checkpoint.pt", map_location="cpu", weights_only=True),
            "training_checkpoint",
            differences,
        )
        reference_log = comparable_log(reference_dir / "train_log.csv")
        resumed_log = comparable_log(resumed_dir / "train_log.csv")
        if reference_log != resumed_log:
            differences.append("train_log: non-timing fields differ")
        stable_metadata_keys = (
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
            "completed_steps",
            "n_log_rows",
        )
        differences.extend(
            f"metadata.{key}: mismatch"
            for key in stable_metadata_keys
            if reference_metadata.get(key) != resumed_metadata.get(key)
        )
        report["objectives"][objective] = {
            "status": "passed" if not differences else "failed",
            "reference_dir": str(reference_dir),
            "resumed_dir": str(resumed_dir),
            "interrupted_status": interrupted_metadata["status"],
            "interrupted_completed_steps": interrupted_metadata["completed_steps"],
            "resume_count": resumed_metadata["resume_count"],
            "final_tensor_count": final_tensor_count,
            "training_checkpoint_tensor_count": training_tensor_count,
            "non_timing_log_rows_compared": len(reference_log),
            "metadata_keys_compared": list(stable_metadata_keys),
            "model_final_file_hashes_identical": reference_metadata["model_final_sha256"]
            == resumed_metadata["model_final_sha256"],
            "differences": differences,
        }
        atomic_write_json(report_path, report)
        if differences:
            raise AssertionError(f"{objective} resume mismatch: {differences}")
    report["status"] = "passed"
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
RUNNER_PATH = PROJECT / "scripts/20_revision_deep_baselines.py"
RUNS = PROJECT / "runs/revision"
CONTROL = RUNS / "stage_c2_early_cuda_control_s001-004_v1"
RESUMED = RUNS / "stage_c2_early_cuda_resumed_s001-004_v1"
REPORT = RUNS / "stage_c2_early_cuda_resume_validation_v1.json"
spec = importlib.util.spec_from_file_location("deep_runner", RUNNER_PATH)
assert spec is not None and spec.loader is not None
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def arguments(out_dir: Path) -> list[str]:
    return [
        str(RUNNER_PATH),
        "--config", str(PROJECT / "configs/revision_deep_early_stopping.yaml"),
        "--subjects", "1", "2", "3", "4",
        "--architectures", "supervised_jepa", "eegnet", "shallow_convnet",
        "--max-steps", "5",
        "--eval-every", "1",
        "--patience", "1",
        "--min-steps", "2",
        "--device", "cuda",
        "--out-dir", str(out_dir),
    ]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if CONTROL.exists() or RESUMED.exists() or REPORT.exists():
        raise FileExistsError("Refusing to reuse CUDA deep-gate artifacts.")
    report = {"status": "running", "control": str(CONTROL), "resumed": str(RESUMED)}
    REPORT.write_text(json.dumps(report, indent=2))
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PROJECT / "src")
    subprocess.run([sys.executable, *arguments(CONTROL)], cwd=PROJECT, env=environment, check=True)

    sys.argv = [str(RUNNER_PATH), *arguments(RESUMED)[1:]]
    original_save = runner.save_deep_checkpoint
    committed = 0

    def interrupting_save(*args, **kwargs):
        nonlocal committed
        progress = original_save(*args, **kwargs)
        committed += 1
        if committed == 2:
            raise KeyboardInterrupt("Intentional post-commit CUDA validation interruption.")
        return progress

    runner.save_deep_checkpoint = interrupting_save
    try:
        runner.main()
    except KeyboardInterrupt:
        pass
    finally:
        runner.save_deep_checkpoint = original_save
    interrupted = json.loads((RESUMED / "metadata.json").read_text())
    if interrupted["status"] != "interrupted" or committed != 2:
        raise AssertionError({"status": interrupted["status"], "committed": committed})
    subprocess.run(
        [sys.executable, *arguments(RESUMED), "--resume"],
        cwd=PROJECT,
        env=environment,
        check=True,
    )

    names = [
        "outer_folds.csv",
        "inner_scores.csv",
        "inner_training_runs.csv",
        "predictions.csv",
        "summary.csv",
        "inner_fold_assignments.json",
        "inner_validation_history.csv",
    ]
    artifacts = {}
    for name in names:
        control_hash = sha256(CONTROL / name)
        resumed_hash = sha256(RESUMED / name)
        artifacts[name] = {
            "control_sha256": control_hash,
            "resumed_sha256": resumed_hash,
            "byte_identical": control_hash == resumed_hash,
        }
    statuses = {
        label: json.loads((directory / "metadata.json").read_text())["status"]
        for label, directory in (("control", CONTROL), ("resumed", RESUMED))
    }
    passed = statuses == {"control": "complete", "resumed": "complete"} and all(
        item["byte_identical"] for item in artifacts.values()
    )
    report.update(
        status="passed" if passed else "failed",
        committed_before_interrupt=committed,
        interrupted_status=interrupted["status"],
        completion_statuses=statuses,
        artifacts=artifacts,
    )
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

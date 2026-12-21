from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path("/root/autodl-tmp/eeg_lejepa")
RUNS = ROOT / "runs/revision"


def main() -> None:
    rows = []
    for path in sorted(RUNS.glob("stage_c*_cuda_v1")):
        if not path.is_dir():
            continue
        metadata_path = path / "metadata.json"
        if not metadata_path.is_file():
            rows.append({"run": path.name, "status": "initializing"})
            continue
        metadata = json.loads(metadata_path.read_text())
        row = {"run": path.name, "status": metadata.get("status")}
        if "completed_steps" in metadata:
            row["completed_steps"] = metadata["completed_steps"]
            row["target_steps"] = metadata.get("training_config", {}).get("n_steps")
            log_path = path / "train_log.csv"
            if log_path.is_file():
                with log_path.open(newline="") as handle:
                    logs = list(csv.DictReader(handle))
                if logs:
                    row["last_logged_step"] = int(logs[-1]["step"]) + 1
                    recent = logs[-10:]
                    elapsed = sum(float(item["wall_dt_s"]) for item in recent[1:])
                    steps = int(recent[-1]["step"]) - int(recent[0]["step"])
                    if elapsed > 0 and steps > 0:
                        row["recent_steps_per_s"] = round(steps / elapsed, 4)
        if "progress" in metadata:
            row["progress"] = {
                key: f"{len(value.get('completed_outer_subjects', []))}/20"
                for key, value in metadata["progress"].items()
            }
        rows.append(row)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

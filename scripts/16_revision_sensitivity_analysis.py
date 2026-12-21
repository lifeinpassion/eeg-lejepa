"""Aggregate the complete frozen sensitivity set without selective inference.

Expected input is one completed extended-grid run containing both tasks. Raw
annotation counts showed that rest and activity are already balanced, so the
originally contemplated rest-subsampling variants would be redundant. The
original-grid headline run is intentionally not pooled or overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

EXPECTED_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
EXPECTED_SUBJECTS = list(range(1, 21))
EXPECTED_SEEDS = [1001, 1002, 1003, 1004, 1005]
EXPECTED_VARIANTS = {"left_right", "rest_balanced_seed42"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def variant_name(task: str, construction: dict[str, object]) -> str:
    if task == "left_right":
        return "left_right"
    if task != "rest_vs_activity":
        raise ValueError(f"Unexpected task: {task}")
    if construction["balance_rest"]:
        return f"rest_balanced_seed{construction['balance_seed']}"
    return "rest_all"


def validate_run(run_dir: Path) -> tuple[dict[str, object], list[dict[str, str]], list[dict[str, str]]]:
    metadata_path = run_dir / "metadata.json"
    comparisons_path = run_dir / "paired_random_comparisons.csv"
    outer_path = run_dir / "outer_folds.csv"
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("status") != "complete":
        raise ValueError(f"Incomplete run: {run_dir}")
    if metadata.get("subjects") != EXPECTED_SUBJECTS:
        raise ValueError(f"Wrong subject cohort: {run_dir}")
    if metadata.get("random_seeds") != EXPECTED_SEEDS:
        raise ValueError(f"Wrong random-control seeds: {run_dir}")
    if metadata.get("feature_source") != "encoder_mean":
        raise ValueError(f"Wrong feature source: {run_dir}")
    if [float(value) for value in metadata.get("c_grid", [])] != EXPECTED_GRID:
        raise ValueError(f"Wrong or non-frozen C grid: {run_dir}")
    if len(metadata.get("checkpoints", [])) != 1:
        raise ValueError(f"Sensitivity runs require exactly one checkpoint: {run_dir}")
    construction = metadata.get("rest_task_construction")
    if not isinstance(construction, dict):
        raise ValueError(f"Missing structured rest-construction metadata: {run_dir}")
    return metadata, read_csv(comparisons_path), read_csv(outer_path)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")

    runs = []
    variants: set[str] = set()
    checkpoint_hashes: set[str] = set()
    for run_dir_arg in args.run_dirs:
        run_dir = run_dir_arg.resolve()
        metadata, comparisons, outer = validate_run(run_dir)
        checkpoint_hashes.add(metadata["checkpoints"][0]["sha256"])
        construction = metadata["rest_task_construction"]
        for task in metadata["tasks"]:
            variant = variant_name(task, construction)
            if variant in variants:
                raise ValueError(f"Duplicate task/construction variant: {variant}")
            variants.add(variant)
            runs.append((run_dir, metadata, task, variant, comparisons, outer))

    if len(args.run_dirs) != 1 or variants != EXPECTED_VARIANTS:
        missing = sorted(EXPECTED_VARIANTS - variants)
        unexpected = sorted(variants - EXPECTED_VARIANTS)
        raise ValueError(
            "Expected exactly one two-task extended-grid run; "
            f"missing={missing}, unexpected={unexpected}, runs={len(args.run_dirs)}"
        )
    if len(checkpoint_hashes) != 1:
        raise ValueError("All sensitivity runs must use the identical checkpoint")

    subject_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    input_hashes: dict[str, str] = {}
    expected_seed_strings = {str(seed) for seed in EXPECTED_SEEDS}
    for run_dir, metadata, task, variant, comparisons, outer in runs:
        for path in (run_dir / "metadata.json", run_dir / "paired_random_comparisons.csv", run_dir / "outer_folds.csv"):
            input_hashes[str(path)] = sha256(path)
        task_rows = [row for row in comparisons if row["task"] == task]
        task_outer = [row for row in outer if row["task"] == task]
        differences = []
        current_subject_rows = []
        for subject in EXPECTED_SUBJECTS:
            paired = [row for row in task_rows if int(row["test_subject"]) == subject]
            if len(paired) != len(EXPECTED_SEEDS) or {row["random_seed"] for row in paired} != expected_seed_strings:
                raise ValueError(f"Incomplete random-control coverage: {variant}, subject {subject}")
            pretrained_auc = {float(row["pretrained_auc"]) for row in paired}
            pretrained_accuracy = {float(row["pretrained_accuracy"]) for row in paired}
            if len(pretrained_auc) != 1 or len(pretrained_accuracy) != 1:
                raise ValueError(f"Inconsistent pretrained values: {variant}, subject {subject}")
            random_auc = np.array([float(row["random_auc"]) for row in paired])
            random_accuracy = np.array([float(row["random_accuracy"]) for row in paired])
            pre_auc = pretrained_auc.pop()
            pre_accuracy = pretrained_accuracy.pop()
            delta_auc = pre_auc - float(random_auc.mean())
            delta_accuracy_pp = 100 * (pre_accuracy - float(random_accuracy.mean()))
            differences.append(delta_auc)
            current_subject_rows.append(
                {
                    "variant": variant,
                    "task": task,
                    "test_subject": subject,
                    "pretrained_auc": pre_auc,
                    "random_mean_auc": float(random_auc.mean()),
                    "random_sd_auc": float(random_auc.std(ddof=1)),
                    "delta_auc": delta_auc,
                    "pretrained_accuracy": pre_accuracy,
                    "random_mean_accuracy": float(random_accuracy.mean()),
                    "delta_accuracy_pp": delta_accuracy_pp,
                }
            )
        subject_rows.extend(current_subject_rows)
        values = np.asarray(differences)
        pretrained_outer = [row for row in task_outer if row["model_kind"] == "pretrained"]
        random_outer = [row for row in task_outer if row["model_kind"] == "random"]
        summary_rows.append(
            {
                "variant": variant,
                "task": task,
                "run_dir": str(run_dir),
                "rest_balance_seed": metadata["rest_task_construction"]["balance_seed"],
                "n_subjects": len(values),
                "n_random_seeds": len(EXPECTED_SEEDS),
                "mean_pretrained_auc": float(np.mean([row["pretrained_auc"] for row in current_subject_rows])),
                "mean_random_auc": float(np.mean([row["random_mean_auc"] for row in current_subject_rows])),
                "mean_delta_auc": float(values.mean()),
                "sd_delta_auc": float(values.std(ddof=1)),
                "median_delta_auc": float(np.median(values)),
                "min_delta_auc": float(values.min()),
                "max_delta_auc": float(values.max()),
                "n_positive_delta_auc": int(np.count_nonzero(values > 0)),
                "mean_delta_accuracy_pp_secondary": float(np.mean([row["delta_accuracy_pp"] for row in current_subject_rows])),
                "pretrained_n_lower_C_boundary": sum(float(row["selected_C"]) == EXPECTED_GRID[0] for row in pretrained_outer),
                "pretrained_n_upper_C_boundary": sum(float(row["selected_C"]) == EXPECTED_GRID[-1] for row in pretrained_outer),
                "random_n_lower_C_boundary": sum(float(row["selected_C"]) == EXPECTED_GRID[0] for row in random_outer),
                "random_n_upper_C_boundary": sum(float(row["selected_C"]) == EXPECTED_GRID[-1] for row in random_outer),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(out_dir / "sensitivity_subjects.csv", subject_rows)
    write_csv(out_dir / "sensitivity_summary.csv", summary_rows)
    analysis_metadata = {
        "analysis_role": "retrospective_posthoc_sensitivity",
        "selection_policy": "One fixed extended grid for both tasks; no adaptive extension",
        "statistical_unit": "subject",
        "random_seed_aggregation": "Arithmetic mean within subject before paired contrast",
        "inference_policy": "Descriptive sensitivity only; no additional p-values or independent-replication claim",
        "c_grid": EXPECTED_GRID,
        "subjects": EXPECTED_SUBJECTS,
        "random_seeds": EXPECTED_SEEDS,
        "checkpoint_sha256": next(iter(checkpoint_hashes)),
        "input_sha256": input_hashes,
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
    }
    (out_dir / "analysis_metadata.json").write_text(json.dumps(analysis_metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

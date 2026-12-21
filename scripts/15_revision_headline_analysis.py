"""Apply the frozen subject-level analysis to a completed headline run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from eeg_slm.eval.paired import exact_sign_flip_mean_pvalue, holm_adjust


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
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


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    metadata_path = run_dir / "metadata.json"
    comparisons_path = run_dir / "paired_random_comparisons.csv"
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("status") != "complete":
        raise ValueError("The headline run is not complete")
    if metadata.get("statistical_unit") != "subject":
        raise ValueError("The run does not contain the frozen subject-level protocol")
    rows = read_csv(comparisons_path)
    subjects = sorted({int(row["test_subject"]) for row in rows})
    tasks = metadata["tasks"]
    expected_seeds = {str(seed) for seed in metadata["random_seeds"]}
    subject_rows = []
    test_rows = []
    for task in tasks:
        task_rows = [row for row in rows if row["task"] == task]
        if {row["test_subject"] for row in task_rows} != {str(s) for s in subjects}:
            raise ValueError(f"Incomplete subject coverage for {task}")
        differences = []
        for subject in subjects:
            paired = [row for row in task_rows if int(row["test_subject"]) == subject]
            if {row["random_seed"] for row in paired} != expected_seeds or len(paired) != len(expected_seeds):
                raise ValueError(f"Incomplete random-control coverage for {task}, subject {subject}")
            pre_auc = {float(row["pretrained_auc"]) for row in paired}
            pre_accuracy = {float(row["pretrained_accuracy"]) for row in paired}
            if len(pre_auc) != 1 or len(pre_accuracy) != 1:
                raise ValueError(f"Inconsistent pretrained scores for {task}, subject {subject}")
            pretrained_auc = pre_auc.pop()
            pretrained_accuracy = pre_accuracy.pop()
            random_auc = np.array([float(row["random_auc"]) for row in paired])
            random_accuracy = np.array([float(row["random_accuracy"]) for row in paired])
            delta_auc = pretrained_auc - float(random_auc.mean())
            delta_accuracy = pretrained_accuracy - float(random_accuracy.mean())
            differences.append(delta_auc)
            subject_rows.append(
                {
                    "task": task,
                    "test_subject": subject,
                    "n_random_seeds": len(paired),
                    "pretrained_auc": pretrained_auc,
                    "random_mean_auc": float(random_auc.mean()),
                    "random_sd_auc": float(random_auc.std(ddof=1)),
                    "delta_auc": delta_auc,
                    "pretrained_accuracy": pretrained_accuracy,
                    "random_mean_accuracy": float(random_accuracy.mean()),
                    "delta_accuracy_pp": 100 * delta_accuracy,
                }
            )
        values = np.asarray(differences)
        pvalue = exact_sign_flip_mean_pvalue(values)
        test_rows.append(
            {
                "task": task,
                "endpoint": "subject-level pretrained minus seed-averaged random AUC",
                "n_subjects": len(subjects),
                "n_random_seeds": len(expected_seeds),
                "n_sign_assignments": 1 << len(subjects),
                "mean_pretrained_auc": float(np.mean([r["pretrained_auc"] for r in subject_rows if r["task"] == task])),
                "mean_random_auc": float(np.mean([r["random_mean_auc"] for r in subject_rows if r["task"] == task])),
                "mean_delta_auc": float(values.mean()),
                "median_delta_auc": float(np.median(values)),
                "sd_delta_auc": float(values.std(ddof=1)),
                "n_positive_delta_auc": int(np.count_nonzero(values > 0)),
                "p_exact_sign_flip_two_sided": pvalue,
                "mean_delta_accuracy_pp_secondary": float(np.mean([r["delta_accuracy_pp"] for r in subject_rows if r["task"] == task])),
            }
        )
    adjusted = holm_adjust(np.array([row["p_exact_sign_flip_two_sided"] for row in test_rows]))
    for row, pvalue in zip(test_rows, adjusted, strict=True):
        row["p_holm_two_tasks"] = float(pvalue)
    subject_path = run_dir / "subject_level_analysis.csv"
    tests_path = run_dir / "statistical_tests.csv"
    analysis_metadata_path = run_dir / "analysis_metadata.json"
    for path in (subject_path, tests_path, analysis_metadata_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    write_csv(subject_path, subject_rows)
    write_csv(tests_path, test_rows)
    analysis_metadata = {
        "analysis_role": "retrospective_revision_re-evaluation",
        "statistical_unit": "subject",
        "random_seed_aggregation": "Arithmetic mean within subject before paired contrast",
        "test": "Exact two-sided sign-flip test on subject mean AUC differences; all 2^n assignments",
        "null_assumption": "Sign symmetry of subject-level paired differences under the null",
        "multiplicity": "Holm correction across the two task-level co-primary AUC tests",
        "secondary_metrics": "Accuracy and balanced accuracy are descriptive; no secondary p-values",
        "scope_limit": "No pretraining-seed inference and no erasure of historical model-development selection",
        "input_sha256": {
            str(metadata_path): sha256(metadata_path),
            str(comparisons_path): sha256(comparisons_path),
        },
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "paired_module_sha256": sha256(Path(exact_sign_flip_mean_pvalue.__code__.co_filename).resolve()),
    }
    analysis_metadata_path.write_text(json.dumps(analysis_metadata, indent=2) + "\n")
    for row in test_rows:
        print(row)


if __name__ == "__main__":
    main()

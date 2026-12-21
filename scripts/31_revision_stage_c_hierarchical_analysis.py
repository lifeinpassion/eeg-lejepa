"""Build hierarchical Stage C subject/pretraining-seed analyses and figure inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from eeg_slm.eval.nested_deep import atomic_write_json

METRICS = ("accuracy", "balanced_accuracy", "auc")
SEEDS = {42, 4201, 4202}
OBJECTIVES = ("sigreg", "masked_reconstruction")
TASKS = ("left_right", "rest_vs_activity")
SUBJECTS = set(range(1, 21))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep-analysis", type=Path, required=True)
    parser.add_argument("--probe-analysis", type=Path, required=True)
    parser.add_argument("--pretraining-audit", type=Path, required=True)
    parser.add_argument("--cbramod-run", type=Path, required=True)
    parser.add_argument("--cbramod-analysis", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".pending")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _validation(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text())
    if report.get("status") != "passed":
        raise ValueError(f"Upstream validation did not pass: {path}")
    return report


def _checkpoint_map(pretraining_dir: Path) -> dict[str, dict[str, Any]]:
    _validation(pretraining_dir / "validation.json")
    rows = _rows(pretraining_dir / "pretraining_summary.csv")
    mapping = {}
    for row in rows:
        identity = {
            "objective": row["objective"],
            "pretraining_seed": int(row["pretraining_seed"]),
            "checkpoint_sha256": row["model_final_sha256"],
        }
        if identity["checkpoint_sha256"] in mapping:
            raise ValueError("Duplicate checkpoint in pretraining audit")
        mapping[identity["checkpoint_sha256"]] = identity
    expected = {(objective, seed) for objective in OBJECTIVES for seed in SEEDS}
    if {(value["objective"], value["pretraining_seed"]) for value in mapping.values()} != expected:
        raise ValueError("Pretraining audit does not contain the complete 2x3 matrix")
    return mapping


def _standardize_records(
    rows: list[dict[str, str]],
    checkpoint_map: dict[str, dict[str, Any]],
    *,
    mode: str,
) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        checkpoint = row["reference_checkpoint_sha256"] if mode == "fine_tuned" else row["checkpoint_sha256"]
        if checkpoint not in checkpoint_map:
            # The immutable historical RTX reference is reported separately, never pooled
            # with the same-host seed-42 bridge as an independent replication.
            continue
        identity = checkpoint_map[checkpoint]
        record = {
            "mode": mode, "task": row["task"], "test_subject": int(row["test_subject"]),
            **identity,
        }
        for metric in METRICS:
            random_key = "random_mean_" + metric if mode == "frozen_probe" else "random_" + metric
            record[f"pretrained_{metric}"] = float(row[f"pretrained_{metric}"])
            record[f"random_{metric}"] = float(row[random_key])
            record[f"delta_{metric}"] = record[f"pretrained_{metric}"] - record[f"random_{metric}"]
        records.append(record)
    expected = {
        (mode, task, objective, seed, subject)
        for task in TASKS for objective in OBJECTIVES for seed in SEEDS for subject in SUBJECTS
    }
    actual = {
        (row["mode"], row["task"], row["objective"], row["pretraining_seed"], row["test_subject"])
        for row in records
    }
    if actual != expected or len(records) != len(expected):
        raise ValueError(f"Incomplete or duplicate {mode} Stage C records")
    return records


def _hierarchical_effects(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(row["mode"], row["task"], row["objective"], row["test_subject"])].append(row)
    subject_rows = []
    for (mode, task, objective, subject), values in sorted(grouped.items()):
        if {row["pretraining_seed"] for row in values} != SEEDS or len(values) != 3:
            raise ValueError(f"Missing pretraining seeds for {mode}/{task}/{objective}/subject {subject}")
        row: dict[str, Any] = {
            "mode": mode, "task": task, "objective": objective, "test_subject": subject,
            "n_pretraining_seeds": 3,
        }
        for metric in METRICS:
            pretrained = np.asarray([value[f"pretrained_{metric}"] for value in values])
            random = np.asarray([value[f"random_{metric}"] for value in values])
            deltas = np.asarray([value[f"delta_{metric}"] for value in values])
            row[f"pretrained_{metric}"] = float(pretrained.mean())
            row[f"random_{metric}"] = float(random.mean())
            row[f"delta_{metric}"] = float(deltas.mean())
            row[f"sd_pretrained_{metric}_across_pretraining_seeds"] = float(pretrained.std(ddof=1))
            row[f"sd_delta_{metric}_across_pretraining_seeds"] = float(deltas.std(ddof=1))
        subject_rows.append(row)

    summary_rows = []
    for mode in sorted({row["mode"] for row in records}):
        for task in TASKS:
            for objective in OBJECTIVES:
                rows = [row for row in subject_rows if row["mode"] == mode and row["task"] == task and row["objective"] == objective]
                if {row["test_subject"] for row in rows} != SUBJECTS or len(rows) != 20:
                    raise ValueError(f"Incomplete hierarchical subjects for {mode}/{task}/{objective}")
                summary: dict[str, Any] = {
                    "mode": mode, "task": task, "objective": objective,
                    "n_subjects": 20, "n_pretraining_seeds": 3,
                    "aggregation": "Pretraining seeds averaged within subject; subject and seed summaries kept separate",
                }
                for metric in METRICS:
                    pretrained = np.asarray([row[f"pretrained_{metric}"] for row in rows])
                    random = np.asarray([row[f"random_{metric}"] for row in rows])
                    deltas = np.asarray([row[f"delta_{metric}"] for row in rows])
                    summary[f"mean_pretrained_{metric}"] = float(pretrained.mean())
                    summary[f"mean_random_{metric}"] = float(random.mean())
                    summary[f"mean_delta_{metric}"] = float(deltas.mean())
                    summary[f"sd_pretrained_{metric}_across_subjects"] = float(pretrained.std(ddof=1))
                    summary[f"sd_delta_{metric}_across_subjects"] = float(deltas.std(ddof=1))
                deltas = np.asarray([row["delta_auc"] for row in rows])
                summary["median_delta_auc_across_subjects"] = float(np.median(deltas))
                summary["min_delta_auc_across_subjects"] = float(deltas.min())
                summary["max_delta_auc_across_subjects"] = float(deltas.max())
                summary["n_subjects_delta_auc_positive"] = int(np.count_nonzero(deltas > 0))
                for quantity in ("pretrained_auc", "delta_auc"):
                    seed_means = []
                    for seed in sorted(SEEDS):
                        selected = [
                            row[quantity] for row in records
                            if row["mode"] == mode and row["task"] == task
                            and row["objective"] == objective and row["pretraining_seed"] == seed
                        ]
                        if len(selected) != 20:
                            raise ValueError("Incomplete pretraining-seed subject means")
                        seed_means.append(float(np.mean(selected)))
                    summary[f"sd_mean_{quantity}_across_pretraining_seeds"] = float(np.std(seed_means, ddof=1))
                    summary["pretraining_seed_mean_" + quantity] = json.dumps(seed_means)
                summary_rows.append(summary)
    return subject_rows, summary_rows


def _objective_contrasts(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    lookup = {
        (row["mode"], row["task"], row["objective"], row["pretraining_seed"], row["test_subject"]): row
        for row in records
    }
    seed_rows = []
    for mode in sorted({row["mode"] for row in records}):
        for task in TASKS:
            for seed in sorted(SEEDS):
                for subject in sorted(SUBJECTS):
                    sigreg = lookup[(mode, task, "sigreg", seed, subject)]
                    masked = lookup[(mode, task, "masked_reconstruction", seed, subject)]
                    row: dict[str, Any] = {
                        "mode": mode, "task": task, "pretraining_seed": seed, "test_subject": subject,
                    }
                    for metric in METRICS:
                        row[f"sigreg_{metric}"] = sigreg[f"pretrained_{metric}"]
                        row[f"masked_reconstruction_{metric}"] = masked[f"pretrained_{metric}"]
                        row[f"delta_sigreg_minus_masked_{metric}"] = sigreg[f"pretrained_{metric}"] - masked[f"pretrained_{metric}"]
                    seed_rows.append(row)
    subject_rows = []
    for mode in sorted({row["mode"] for row in records}):
        for task in TASKS:
            for subject in sorted(SUBJECTS):
                values = [row for row in seed_rows if row["mode"] == mode and row["task"] == task and row["test_subject"] == subject]
                row: dict[str, Any] = {
                    "mode": mode, "task": task, "test_subject": subject, "n_pretraining_seeds": 3,
                }
                for metric in METRICS:
                    for name in ("sigreg", "masked_reconstruction", "delta_sigreg_minus_masked"):
                        array = np.asarray([value[f"{name}_{metric}"] for value in values])
                        row[f"{name}_{metric}"] = float(array.mean())
                        if name == "delta_sigreg_minus_masked":
                            row[f"sd_delta_across_pretraining_seeds_{metric}"] = float(array.std(ddof=1))
                subject_rows.append(row)
    summary_rows = []
    for mode in sorted({row["mode"] for row in records}):
        for task in TASKS:
            rows = [row for row in subject_rows if row["mode"] == mode and row["task"] == task]
            summary: dict[str, Any] = {
                "mode": mode, "task": task, "contrast": "sigreg_minus_masked_reconstruction",
                "n_subjects": 20, "n_pretraining_seeds": 3,
            }
            for metric in METRICS:
                for name in ("sigreg", "masked_reconstruction", "delta_sigreg_minus_masked"):
                    summary[f"mean_{name}_{metric}"] = float(np.mean([row[f"{name}_{metric}"] for row in rows]))
                deltas = np.asarray([row[f"delta_sigreg_minus_masked_{metric}"] for row in rows])
                summary[f"sd_delta_across_subjects_{metric}"] = float(deltas.std(ddof=1))
            deltas = np.asarray([row["delta_sigreg_minus_masked_auc"] for row in rows])
            summary["median_delta_auc_across_subjects"] = float(np.median(deltas))
            summary["n_subjects_delta_auc_positive"] = int(np.count_nonzero(deltas > 0))
            seed_means = [
                float(np.mean([
                    row["delta_sigreg_minus_masked_auc"] for row in seed_rows
                    if row["mode"] == mode and row["task"] == task and row["pretraining_seed"] == seed
                ]))
                for seed in sorted(SEEDS)
            ]
            summary["pretraining_seed_mean_delta_auc"] = json.dumps(seed_means)
            summary["sd_mean_delta_auc_across_pretraining_seeds"] = float(np.std(seed_means, ddof=1))
            summary_rows.append(summary)
    return seed_rows, subject_rows, summary_rows


def _figure_rows(
    records: list[dict[str, Any]],
    effect_subjects: list[dict[str, Any]],
    objective_seed_rows: list[dict[str, Any]],
    objective_subjects: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for row in records:
        rows.append({
            "mode": row["mode"], "task": row["task"], "contrast": "pretrained_minus_random",
            "aggregation": "per_pretraining_seed", "objective": row["objective"],
            "pretraining_seed": row["pretraining_seed"], "test_subject": row["test_subject"],
            "delta_auc": row["delta_auc"],
        })
    for row in effect_subjects:
        rows.append({
            "mode": row["mode"], "task": row["task"], "contrast": "pretrained_minus_random",
            "aggregation": "pretraining_seed_averaged_within_subject", "objective": row["objective"],
            "pretraining_seed": "", "test_subject": row["test_subject"], "delta_auc": row["delta_auc"],
        })
    for row in objective_seed_rows:
        rows.append({
            "mode": row["mode"], "task": row["task"], "contrast": "sigreg_minus_masked_reconstruction",
            "aggregation": "per_pretraining_seed", "objective": "sigreg_minus_masked_reconstruction",
            "pretraining_seed": row["pretraining_seed"], "test_subject": row["test_subject"],
            "delta_auc": row["delta_sigreg_minus_masked_auc"],
        })
    for row in objective_subjects:
        rows.append({
            "mode": row["mode"], "task": row["task"], "contrast": "sigreg_minus_masked_reconstruction",
            "aggregation": "pretraining_seed_averaged_within_subject", "objective": "sigreg_minus_masked_reconstruction",
            "pretraining_seed": "", "test_subject": row["test_subject"],
            "delta_auc": row["delta_sigreg_minus_masked_auc"],
        })
    return rows


def _cbramod_effects(
    run_dir: Path,
    analysis_dir: Path,
    frozen_subject_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    _validation(analysis_dir / "validation.json")
    metadata = json.loads((run_dir / "metadata.json").read_text())
    if metadata.get("status") != "complete" or metadata.get("analysis_role") != "retrospective_stage_c4_public_cbramod":
        raise ValueError("Unexpected or incomplete CBraMod run")
    outer = _rows(run_dir / "outer_folds.csv")
    lookup = {(row["task"], int(row["test_subject"])): row for row in outer}
    if len(lookup) != 40 or len(outer) != 40:
        raise ValueError("CBraMod outer rows are incomplete or duplicated")
    subject_rows = []
    for row in frozen_subject_rows:
        public = lookup[(row["task"], row["test_subject"])]
        subject_rows.append({
            "task": row["task"], "objective": row["objective"], "test_subject": row["test_subject"],
            "objective_auc": row["pretrained_auc"], "cbramod_auc": float(public["auc"]),
            "delta_objective_minus_cbramod_auc": row["pretrained_auc"] - float(public["auc"]),
            "objective_accuracy": row["pretrained_accuracy"], "cbramod_accuracy": float(public["accuracy"]),
            "delta_objective_minus_cbramod_accuracy_pp": 100 * (row["pretrained_accuracy"] - float(public["accuracy"])),
        })
    if len(subject_rows) != 80:
        raise ValueError("CBraMod/frozen-objective paired rows are incomplete")
    summary_rows = []
    for task in TASKS:
        for objective in OBJECTIVES:
            rows = [row for row in subject_rows if row["task"] == task and row["objective"] == objective]
            deltas = np.asarray([row["delta_objective_minus_cbramod_auc"] for row in rows])
            summary_rows.append({
                "task": task, "objective": objective, "n_subjects": 20,
                "mean_objective_auc": float(np.mean([row["objective_auc"] for row in rows])),
                "mean_cbramod_auc": float(np.mean([row["cbramod_auc"] for row in rows])),
                "mean_delta_auc": float(deltas.mean()), "sd_delta_auc_across_subjects": float(deltas.std(ddof=1)),
                "median_delta_auc": float(np.median(deltas)), "n_subjects_delta_auc_positive": int(np.count_nonzero(deltas > 0)),
                "scope": "External-corpus public comparator; not architecture-, compute-, parameter-, or preprocessing-matched",
            })
    return subject_rows, summary_rows


def main() -> None:
    args = parse_args()
    deep_dir = args.deep_analysis.resolve()
    probe_dir = args.probe_analysis.resolve()
    pretraining_dir = args.pretraining_audit.resolve()
    _validation(deep_dir / "validation.json")
    _validation(probe_dir / "validation.json")
    checkpoint_map = _checkpoint_map(pretraining_dir)
    deep_records = _standardize_records(
        _rows(deep_dir / "paired_initialization_subjects.csv"), checkpoint_map, mode="fine_tuned"
    )
    probe_records = _standardize_records(
        _rows(probe_dir / "subject_metrics.csv"), checkpoint_map, mode="frozen_probe"
    )
    records = [*probe_records, *deep_records]
    effect_subjects, effect_summary = _hierarchical_effects(records)
    objective_seed_rows, objective_subjects, objective_summary = _objective_contrasts(records)
    figure_rows = _figure_rows(records, effect_subjects, objective_seed_rows, objective_subjects)
    frozen_subjects = [row for row in effect_subjects if row["mode"] == "frozen_probe"]
    public_subjects, public_summary = _cbramod_effects(
        args.cbramod_run.resolve(), args.cbramod_analysis.resolve(), frozen_subjects
    )

    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    outputs = {
        "hierarchical_effect_subjects.csv": effect_subjects,
        "hierarchical_effect_summary.csv": effect_summary,
        "objective_contrast_seed_subjects.csv": objective_seed_rows,
        "objective_contrast_hierarchical_subjects.csv": objective_subjects,
        "objective_contrast_summary.csv": objective_summary,
        "public_cbramod_contrast_subjects.csv": public_subjects,
        "public_cbramod_contrast_summary.csv": public_summary,
        "figure_effects.csv": figure_rows,
    }
    for name, rows in outputs.items():
        _write_csv(out_dir / name, rows)
    input_paths = [
        deep_dir / "validation.json", deep_dir / "paired_initialization_subjects.csv",
        probe_dir / "validation.json", probe_dir / "subject_metrics.csv",
        pretraining_dir / "validation.json", pretraining_dir / "pretraining_summary.csv",
        args.cbramod_analysis.resolve() / "validation.json",
        args.cbramod_run.resolve() / "metadata.json", args.cbramod_run.resolve() / "outer_folds.csv",
    ]
    report = {
        "status": "passed", "analysis_role": "retrospective_stage_c_hierarchical_analysis",
        "statistical_unit": "subject",
        "pretraining_seed_policy": "Three same-host seeds per objective; historical seed-42 checkpoint is separate",
        "random_seed_policy": "Random-encoder and downstream final seeds are controls/optimization variability, not pretraining replications",
        "inference_policy": "Descriptive only; no p-values, confirmatory claims, or post-result protocol selection",
        "n_per_seed_effect_rows": len(records),
        "n_hierarchical_effect_subject_rows": len(effect_subjects),
        "n_objective_contrast_seed_rows": len(objective_seed_rows),
        "n_figure_rows": len(figure_rows),
        "c5_scope": "Full BCI-IV-2a compliance gate not completed; acknowledged scope reduction",
        "input_sha256": {str(path): _sha256(path) for path in input_paths},
        "analysis_script_sha256": _sha256(Path(__file__).resolve()),
    }
    atomic_write_json(out_dir / "validation.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "input_sha256"}, indent=2))


if __name__ == "__main__":
    main()

"""Regression tests for hierarchical Stage C result aggregation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


def _analysis():
    path = Path(__file__).resolve().parents[1] / "scripts/31_revision_stage_c_hierarchical_analysis.py"
    spec = importlib.util.spec_from_file_location("revision_stage_c_hierarchical", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _records():
    records = []
    for task_index, task in enumerate(("left_right", "rest_vs_activity")):
        for objective_index, objective in enumerate(("sigreg", "masked_reconstruction")):
            for seed_index, seed in enumerate((42, 4201, 4202)):
                for subject in range(1, 21):
                    pretrained = 0.55 + 0.001 * subject + 0.002 * task_index + 0.01 * objective_index + 0.001 * seed_index
                    random = 0.50 + 0.0005 * subject + 0.001 * task_index
                    records.append(
                        {
                            "mode": "frozen_probe",
                            "task": task,
                            "objective": objective,
                            "pretraining_seed": seed,
                            "test_subject": subject,
                            "pretrained_auc": pretrained,
                            "random_auc": random,
                            "delta_auc": pretrained - random,
                            "pretrained_accuracy": pretrained - 0.05,
                            "random_accuracy": random - 0.05,
                            "delta_accuracy": pretrained - random,
                            "pretrained_balanced_accuracy": pretrained - 0.04,
                            "random_balanced_accuracy": random - 0.04,
                            "delta_balanced_accuracy": pretrained - random,
                        }
                    )
    return records


def test_hierarchical_effects_keep_subject_and_pretraining_seed_dispersion_separate() -> None:
    analysis = _analysis()
    records = _records()
    subjects, summaries = analysis._hierarchical_effects(records)
    assert len(records) == 240
    assert len(subjects) == 80
    assert len(summaries) == 4
    first = next(row for row in subjects if row["task"] == "left_right" and row["objective"] == "sigreg" and row["test_subject"] == 1)
    expected_seed_values = [0.551 + 0.001 * index for index in range(3)]
    assert np.isclose(first["pretrained_auc"], np.mean(expected_seed_values))
    assert np.isclose(first["sd_pretrained_auc_across_pretraining_seeds"], np.std(expected_seed_values, ddof=1))
    summary = next(row for row in summaries if row["task"] == "left_right" and row["objective"] == "sigreg")
    assert summary["n_subjects"] == 20
    assert summary["n_pretraining_seeds"] == 3
    assert summary["sd_mean_delta_auc_across_pretraining_seeds"] > 0
    assert summary["sd_delta_auc_across_subjects"] > 0
    assert summary["sd_mean_delta_auc_across_pretraining_seeds"] != summary["sd_delta_auc_across_subjects"]


def test_objective_contrasts_are_matched_by_task_subject_and_seed() -> None:
    analysis = _analysis()
    records = _records()
    seed_rows, subject_rows, summaries = analysis._objective_contrasts(records)
    assert len(seed_rows) == 120
    assert len(subject_rows) == 40
    assert len(summaries) == 2
    row = next(row for row in seed_rows if row["task"] == "left_right" and row["pretraining_seed"] == 42 and row["test_subject"] == 1)
    assert np.isclose(row["delta_sigreg_minus_masked_auc"], -0.01)
    hierarchical = next(row for row in subject_rows if row["task"] == "left_right" and row["test_subject"] == 1)
    assert np.isclose(hierarchical["delta_sigreg_minus_masked_auc"], -0.01)
    assert np.isclose(hierarchical["sd_delta_across_pretraining_seeds_auc"], 0)


def test_figure_input_distinguishes_per_seed_and_subject_averaged_effects() -> None:
    analysis = _analysis()
    records = _records()
    effect_subjects, _ = analysis._hierarchical_effects(records)
    objective_seeds, objective_subjects, _ = analysis._objective_contrasts(records)
    figure = analysis._figure_rows(records, effect_subjects, objective_seeds, objective_subjects)
    assert len(figure) == 480
    assert sum(row["aggregation"] == "per_pretraining_seed" for row in figure) == 360
    assert sum(row["aggregation"] == "pretraining_seed_averaged_within_subject" for row in figure) == 120
    assert {row["contrast"] for row in figure} == {
        "pretrained_minus_random",
        "sigreg_minus_masked_reconstruction",
    }

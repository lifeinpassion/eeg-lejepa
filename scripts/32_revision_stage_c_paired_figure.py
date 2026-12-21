"""Render the audited Stage C paired subject-level effects figure."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

MODES = (("frozen_probe", "Frozen probe"), ("fine_tuned", "Fine-tuning"))
TASKS = (("left_right", "Left–right motor imagery"), ("rest_vs_activity", "Rest–activity"))
CONTRASTS = (
    ("pretrained_minus_random", "sigreg", "SIGReg − random", "#0072B2"),
    ("pretrained_minus_random", "masked_reconstruction", "Masked − random", "#D55E00"),
    ("sigreg_minus_masked_reconstruction", "sigreg_minus_masked_reconstruction", "SIGReg − masked", "#009E73"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    analysis_dir = args.analysis_dir.resolve()
    validation = json.loads((analysis_dir / "validation.json").read_text())
    if validation.get("status") != "passed":
        raise ValueError("Hierarchical analysis has not passed")
    source = analysis_dir / "figure_effects.csv"
    data = rows(source)
    if len(data) != 960 or validation.get("n_figure_rows") != len(data):
        raise ValueError("Unexpected figure-row count")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.65), sharex=True, sharey=True)
    summary = []
    for row_index, (mode, mode_label) in enumerate(MODES):
        for col_index, (task, task_label) in enumerate(TASKS):
            ax = axes[row_index, col_index]
            ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--", zorder=1)
            for x, (contrast, objective, label, color) in enumerate(CONTRASTS):
                subject_values = np.asarray([
                    float(row["delta_auc"]) for row in data
                    if row["mode"] == mode and row["task"] == task
                    and row["contrast"] == contrast and row["objective"] == objective
                    and row["aggregation"] == "pretraining_seed_averaged_within_subject"
                ])
                per_seed = [
                    (int(row["pretraining_seed"]), float(row["delta_auc"])) for row in data
                    if row["mode"] == mode and row["task"] == task
                    and row["contrast"] == contrast and row["objective"] == objective
                    and row["aggregation"] == "per_pretraining_seed"
                ]
                if len(subject_values) != 20 or len(per_seed) != 60:
                    raise ValueError(f"Incomplete effects for {mode}/{task}/{label}")
                seed_means = [
                    float(np.mean([value for seed, value in per_seed if seed == pretraining_seed]))
                    for pretraining_seed in (42, 4201, 4202)
                ]
                jitter = np.random.default_rng(20261221 + 100 * row_index + 10 * col_index + x).uniform(
                    -0.085, 0.085, len(subject_values)
                )
                ax.scatter(
                    np.full(len(subject_values), x) + jitter,
                    subject_values,
                    s=13,
                    color=color,
                    alpha=0.42,
                    edgecolors="none",
                    zorder=2,
                )
                mean = float(subject_values.mean())
                sd = float(subject_values.std(ddof=1))
                ax.errorbar(
                    x,
                    mean,
                    yerr=sd,
                    fmt="D",
                    markersize=5.5,
                    markerfacecolor="white",
                    markeredgecolor=color,
                    markeredgewidth=1.4,
                    ecolor=color,
                    elinewidth=1.25,
                    capsize=4,
                    capthick=1.25,
                    zorder=4,
                )
                ax.scatter(
                    np.full(3, x), seed_means, marker="x", s=34, linewidths=1.35,
                    color="#222222", zorder=5,
                )
                summary.append({
                    "mode": mode, "task": task, "contrast": label,
                    "n_subjects": len(subject_values), "mean_delta_auc": mean,
                    "sd_delta_auc_across_subjects": sd,
                    "pretraining_seed_mean_delta_auc": seed_means,
                })
            if row_index == 0:
                ax.set_title(task_label, pad=7, fontweight="bold")
            if col_index == 0:
                ax.set_ylabel(f"{mode_label}\nPaired ΔAUC")
            ax.set_xlim(-0.55, 2.55)
            ax.set_ylim(-0.32, 0.53)
            ax.set_yticks(np.arange(-0.3, 0.51, 0.1))
            ax.grid(axis="y", color="#DDDDDD", linewidth=0.55, alpha=0.75, zorder=0)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            if row_index == 1:
                ax.set_xticks(range(3), [item[2].replace(" − ", "\n− ") for item in CONTRASTS])
            else:
                ax.tick_params(axis="x", length=0)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#666666",
               markeredgecolor="none", alpha=0.45, markersize=4.5,
               label="Subject effect"),
        Line2D([0], [0], marker="D", color="#555555", markerfacecolor="white",
               markersize=5.5, linewidth=1, label="Mean ± subject SD"),
        Line2D([0], [0], marker="x", color="#222222", linestyle="none",
               markersize=5.5, linewidth=1.2, label="Pretraining-seed mean"),
        *[Line2D([0], [0], marker="s", color=color, linestyle="none", markersize=5.5, label=label)
          for _, _, label, color in CONTRASTS],
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.008))
    fig.suptitle("Paired subject-level effects across objectives and adaptation modes", y=0.995, fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.095, right=0.985, top=0.90, bottom=0.265, wspace=0.12, hspace=0.22)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "paired_effects.png"
    pdf = out_dir / "paired_effects.pdf"
    fig.savefig(png, dpi=600, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    report = {
        "status": "passed",
        "analysis_role": "retrospective_stage_c_paired_effects_figure",
        "statistical_unit": "subject",
        "subject_points_per_contrast": 20,
        "pretraining_seed_means_per_contrast": 3,
        "n_input_rows": len(data),
        "input_sha256": sha256(source),
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "output_sha256": {png.name: sha256(png), pdf.name: sha256(pdf)},
        "summary": summary,
    }
    (out_dir / "paired_effects_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "summary"}, indent=2))


if __name__ == "__main__":
    main()

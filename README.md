# EEG-LeJEPA retrospective cross-subject revision

This repository contains the revised manuscript, analysis code, frozen configurations, validation records, and small derived result tables for **“Compact SIGReg-Pretrained EEG Encoders: A Retrospective Cross-Subject Study of Linear Probing and Fine-Tuning.”**

The study is retrospective, descriptive, and single-corpus. The full BCI-IV-2a gate was not completed and is an acknowledged scope reduction. No cross-dataset recipe, scaling law, universal SIGReg superiority, or embedded-deployment claim is supported.

## Large-artifact release

The complete evaluated checkpoints, per-fold predictions, inner-selection traces, early-stopping histories, raw-data hashes, immutable source snapshots, logs, and audit reports are attached to the GitHub release:

**[Stage C revision artifacts, 2026-12-21](https://github.com/lifeinpassion/eeg-lejepa/releases/tag/stage-c-revision-20261221)**

| Asset | Bytes | Contents |
|---|---:|---|
| `eeg_stage_c_pretraining_probes_v1.tar` | 265,246,720 | Six same-host SIGReg/masked-reconstruction pretraining runs, six new frozen-probe runs, the historical frozen probe, logs, exit sidecars, and pretraining/probe audits |
| `eeg_stage_c_deep_analysis_v1.tar` | 1,246,320,640 | Ten deterministic early-stopped end-to-end evaluations, durable per-fold generations, all predictions and inner histories, and the remote deep audit |
| `eeg_comparators_historical_v1.tar` | 40,215,040 | Historical SIGReg checkpoint, official CBraMod checkpoint and full outputs, CBraMod resume records, and full FBCSP/comparison outputs |
| `eeg_rtx_gate_records_v1.tar` | 61,440 | RTX test, pretraining-resume, deterministic-repeat, and all-architecture interruption/resume records and host-side helper scripts |

The release notes list each asset’s SHA-256. After downloading, compute `shasum -a 256 <asset>` and compare it with the corresponding release-note value.

Each archive uses paths relative to the project root. Inspect or extract archives in a separate working directory before combining them with this source tree. Archived metadata intentionally retains original absolute execution paths as provenance.

## Repository contents

- `src/`, `scripts/`, `tests/`, `configs/`: current EEG-LeJEPA, nested-probe, deep-baseline, alternative-objective, CBraMod, and analysis implementations.
- `main_mme.pdf`: clean revised manuscript.
- `main_mme_marked.pdf`: inline marked manuscript with red-strikethrough deletions and blue additions.
- `revisions/rebuttal.pdf`: point-by-point reviewer responses with manuscript locations.
- `figures/`: paired-effects figure and its validation record.
- `runs/revision/stage_c_*_local_*`: portable local audit outputs and derived analysis tables.
- `runs/revision/stage_c4_cbramod_s001-020_v1_analysis`: independent CBraMod validation output.
- `runs/revision/*validation*.json`, `rtx_*`: retrieved hardware/resume gate records, including the preserved failed nondeterministic gate.
- `DECISIONS.md`: protocol history, corrections, execution provenance, and final release audit.

## Validation summary

- Six pretraining audits: 6,006 finite scheduled log rows, 273 final-to-training tensor matches, 396 immutable source-snapshot hashes, and 150 raw-data hashes per run.
- Seven-run frozen-probe audit: 1,680 outer metric sets and inner selections, 351,120 inner-subject scores, 113,400 predictions, and 1,400 paired random-control comparisons.
- Ten-run deep audit: 1,200 outer metric sets, 3,600 replayed inner training runs, 400 learning-rate/budget selections, 81,000 predictions, and 660 source-snapshot hashes.
- Hierarchical analysis: 480 per-pretraining-seed effects, 160 subject-level hierarchical effects, 240 objective-contrast seed rows, and 960 figure-ready rows.
- RTX regression suite: 88 passed and 1 skipped. Final manuscript/rebuttal audit: 220 assertions passed; all 16 reviewer responses contain locations.

## Development setup

Python 3.11 or 3.12 is supported by the package metadata. A minimal development installation is:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The PhysioNet EEG Motor Movement/Imagery Database is publicly available from PhysioNet and is not redistributed as raw data in this release. The exact execution environment, package versions, source hashes, and raw-input hashes are recorded in each run’s metadata. The historical RTX 5090 checkpoint is separate from the new same-host RTX PRO 6000 seed-42 bridge.

The vendored CBraMod source and weights remain subject to their respective included/upstream licenses. No additional license for the revised EEG-LeJEPA code is asserted by this release note.

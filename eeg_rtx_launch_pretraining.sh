#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/eeg_lejepa
PY=/root/miniconda3/bin/python
cd "$ROOT"
mkdir -p runs/revision
launch() {
    local objective="$1"
    local seed="$2"
    local label="$3"
    local out="$ROOT/runs/revision/$label"
    if [ -e "$out" ] || [ -e "$ROOT/runs/revision/$label.exit" ]; then
        printf 'Refusing to reuse %s\n' "$label" >&2
        return 1
    fi
    screen -dmS "$label" bash -lc "cd '$ROOT' && export PYTHONPATH='$ROOT/src' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && '$PY' '$ROOT/scripts/23_revision_pretraining.py' --objective '$objective' --seed '$seed' --device cuda --out-dir '$out' > '$ROOT/runs/revision/$label.log' 2>&1; echo \$? > '$ROOT/runs/revision/$label.exit'"
    printf 'Launched %s\n' "$label"
}
launch sigreg 42 stage_c1_sigreg_seed42_cuda_v1
launch sigreg 4201 stage_c1_sigreg_seed4201_cuda_v1
launch sigreg 4202 stage_c1_sigreg_seed4202_cuda_v1
launch masked_reconstruction 42 stage_c3_masked_seed42_cuda_v1
launch masked_reconstruction 4201 stage_c3_masked_seed4201_cuda_v1
launch masked_reconstruction 4202 stage_c3_masked_seed4202_cuda_v1
screen -ls

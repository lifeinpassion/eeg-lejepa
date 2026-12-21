#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/eeg_lejepa
PY=/root/miniconda3/bin/python
cd "$ROOT"
launch() {
    local label="$1"
    local checkpoint="$2"
    local out="$ROOT/runs/revision/$label"
    if [ ! -f "$checkpoint" ]; then
        printf 'Missing checkpoint for %s: %s\n' "$label" "$checkpoint" >&2
        return 1
    fi
    if [ -e "$out" ] || [ -e "$ROOT/runs/revision/$label.exit" ]; then
        printf 'Refusing to reuse %s\n' "$label" >&2
        return 1
    fi
    screen -dmS "$label" bash -lc "cd '$ROOT' && export PYTHONPATH='$ROOT/src' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && '$PY' '$ROOT/scripts/18_revision_common_probe.py' --ckpt '$checkpoint' --device cuda --out-dir '$out' > '$ROOT/runs/revision/$label.log' 2>&1; echo \$? > '$ROOT/runs/revision/$label.exit'"
    printf 'Launched %s\n' "$label"
}
for seed in 42 4201 4202; do
    launch "stage_c1_sigreg_seed${seed}_probe_cuda_v1" "$ROOT/runs/revision/stage_c1_sigreg_seed${seed}_cuda_v1/model_final.pt"
    launch "stage_c3_masked_seed${seed}_probe_cuda_v1" "$ROOT/runs/revision/stage_c3_masked_seed${seed}_cuda_v1/model_final.pt"
done
screen -ls

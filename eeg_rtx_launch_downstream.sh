#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/eeg_lejepa
PY=/root/miniconda3/bin/python
CONFIG="$ROOT/configs/revision_deep_early_stopping.yaml"
cd "$ROOT"
launch() {
    local label="$1"
    local initialization="$2"
    local architecture="$3"
    local checkpoint="${4:-$ROOT/runs/clean-s51-100-10k/model_final.pt}"
    local out="$ROOT/runs/revision/$label"
    if [ ! -f "$checkpoint" ]; then
        printf 'Missing checkpoint for %s: %s\n' "$label" "$checkpoint" >&2
        return 1
    fi
    if [ -e "$out" ] || [ -e "$ROOT/runs/revision/$label.exit" ]; then
        printf 'Refusing to reuse %s\n' "$label" >&2
        return 1
    fi
    screen -dmS "$label" bash -lc "cd '$ROOT' && export PYTHONPATH='$ROOT/src' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && '$PY' '$ROOT/scripts/20_revision_deep_baselines.py' --config '$CONFIG' --reference-ckpt '$checkpoint' --initialization '$initialization' --architectures '$architecture' --device cuda --out-dir '$out' > '$ROOT/runs/revision/$label.log' 2>&1; echo \$? > '$ROOT/runs/revision/$label.exit'"
    printf 'Launched %s\n' "$label"
}
launch stage_c2_random_supervised_jepa_early_cuda_v1 random supervised_jepa
launch stage_c2_historical_pretrained_early_cuda_v1 pretrained supervised_jepa "$ROOT/runs/clean-s51-100-10k/model_final.pt"
launch stage_c2_eegnet_early_cuda_v1 random eegnet
launch stage_c2_shallow_convnet_early_cuda_v1 random shallow_convnet
for seed in 42 4201 4202; do
    launch "stage_c1_sigreg_seed${seed}_early_cuda_v1" pretrained supervised_jepa "$ROOT/runs/revision/stage_c1_sigreg_seed${seed}_cuda_v1/model_final.pt"
    launch "stage_c3_masked_seed${seed}_early_cuda_v1" pretrained supervised_jepa "$ROOT/runs/revision/stage_c3_masked_seed${seed}_cuda_v1/model_final.pt"
done
screen -ls

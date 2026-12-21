#!/usr/bin/env bash
set -u
ROOT=/root/autodl-tmp/eeg_lejepa
PY=/root/miniconda3/bin/python
cd "$ROOT"
mkdir -p runs/revision
export PYTHONPATH="$ROOT/src"
run_step() {
    local name="$1"
    shift
    "$@" > "$ROOT/runs/revision/$name.log" 2>&1
    local code=$?
    printf '%s\n' "$code" > "$ROOT/runs/revision/$name.exit"
    if [ "$code" -ne 0 ]; then
        printf '%s failed with exit %s\n' "$name" "$code"
        exit "$code"
    fi
    printf '%s passed\n' "$name"
}
run_step rtx_pytest_v1 "$PY" -m pytest tests -q
run_step rtx_pretraining_resume_v1 "$PY" scripts/27_revision_pretraining_resume.py --device cuda --out-prefix runs/revision/stage_c_cuda_resume_smoke_v1 --report runs/revision/stage_c_cuda_resume_validation_v1.json
run_step rtx_deep_gate_v1 "$PY" eeg_rtx_deep_gate.py
"$PY" -m pip freeze > runs/revision/rtx_environment_freeze_v1.txt

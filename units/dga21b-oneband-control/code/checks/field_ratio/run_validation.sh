#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
py="$HOME/workspace/superconductor/.compute/envs/b/bin/python"
"$py" campaign.py configs/manifest_field_validation.json
exec timeout 3600 taskset -c 0 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" checks/field_ratio/validation.py "$HOME/.cache/dga21b/field-validation-256/paired"

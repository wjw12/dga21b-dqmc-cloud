#!/usr/bin/env bash
# Run once when the doubled A15 file appears, in a detached capped service.
set -euo pipefail
cd "$(dirname "$0")"
py="$HOME/workspace/superconductor/.compute/envs/b/bin/python"
v="$HOME/.cache/dga21b/v1"
out="$v/v1_4x2_b9p64_a15_double"
while systemctl --user is-active --quiet dga21b-v1-double; do sleep 10; done
# A new HDF5 file may exist briefly before its writer closes and the ledger commits.
"$py" - "$v/ledger.json" configs/manifest_v1_double_bunny.json <<'PY'
import json, sys
from pathlib import Path
ledger, manifest = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
for job in manifest["jobs"]:
    name = job["name"]
    tasks = ([f"{name}/w{i+1}" for i in range(job["walkers"])] + [f"{name}/reduce"]
             if job["type"] == "dqmc" else [name])
    assert all(ledger["state"][k] == "complete" for k in tasks), name
PY
steps=()
for n in 192 256 384; do
    run="$v/v1_4x2_b9p64_lt$n"
    "$py" checks/check_hopping.py "$run"
    steps+=("$run/obs.h5")
done
rc=0
"$py" compare.py --mode v1 --reference "$v/ed_4x2_b9p64/obs_ed.h5" \
    --test "$out/obs.h5" --out "$out/comparison.json" || rc=$?
if ((rc > 2)); then exit "$rc"; fi
"$py" checks/v1_time_steps.py "$out/comparison.json" "${steps[@]}" > "$out/time_steps.csv"
if ((rc == 0)); then
    bash launch_campaign.sh configs/manifest_prod_bunny.json "$py"
fi

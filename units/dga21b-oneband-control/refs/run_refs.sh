#!/usr/bin/env bash
# R1 (Varney 2009) and R2 (Sengupta 2002) reproductions: eight single-walker SmoQyDQMC runs, then the gates.
# usage: bash run_refs.sh OUTDIR "CPU0 CPU1 CPU2 CPU3"   (run under a memory cap of at least 5 GB: ~1 GB per Julia process)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="$(dirname "$(git -C "$here" rev-parse --path-format=absolute --git-common-dir)")"
J="$main/.compute/envs/julia/bin/julia"
PY="$main/.compute/envs/b/bin/python"
O="${1:?outdir}"; read -r -a C <<< "${2:-0 1 2 3}"
mkdir -p "$O/varney" "$O/sengupta"
# args: sID L U beta dtau N_therm N_meas N_bins seed integrated outdir
taskset -c "${C[0]}" "$J" "$here/smoqy_hubbard.jl" 1 10 8.0 12.0 0.05 500 3000 30 101 0 "$O/varney" > "$O/varney/u8_dt05.log" 2>&1 &
taskset -c "${C[1]}" "$J" "$here/smoqy_hubbard.jl" 2 10 8.0 12.0 0.1 500 3000 30 102 0 "$O/varney" > "$O/varney/u8_dt10.log" 2>&1 &
taskset -c "${C[2]}" "$J" "$here/smoqy_hubbard.jl" 3 10 12.0 12.0 0.05 500 3000 30 103 0 "$O/varney" > "$O/varney/u12_dt05.log" 2>&1 &
taskset -c "${C[3]}" "$J" "$here/smoqy_hubbard.jl" 4 10 12.0 12.0 0.1 500 3000 30 104 0 "$O/varney" > "$O/varney/u12_dt10.log" 2>&1 &
wait
taskset -c "${C[0]}" "$J" "$here/smoqy_hubbard.jl" 1 8 6.0 3.0 0.05 1000 20000 40 201 1 "$O/sengupta" > "$O/sengupta/u6_dt05.log" 2>&1 &
taskset -c "${C[1]}" "$J" "$here/smoqy_hubbard.jl" 2 8 8.0 3.0 0.05 1000 20000 40 202 1 "$O/sengupta" > "$O/sengupta/u8_dt05.log" 2>&1 &
taskset -c "${C[2]}" "$J" "$here/smoqy_hubbard.jl" 3 8 6.0 3.0 0.1 1000 20000 40 203 1 "$O/sengupta" > "$O/sengupta/u6_dt10.log" 2>&1 &
taskset -c "${C[3]}" "$J" "$here/smoqy_hubbard.jl" 4 8 8.0 3.0 0.1 1000 20000 40 204 1 "$O/sengupta" > "$O/sengupta/u8_dt10.log" 2>&1 &
wait
"$PY" -I "$here/ref_check.py" "$O/varney" "$O/sengupta"

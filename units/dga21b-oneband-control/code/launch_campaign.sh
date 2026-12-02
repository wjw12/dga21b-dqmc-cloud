#!/usr/bin/env bash
# Start (or restart) a campaign manifest as a detached, memory-capped transient systemd user service.
#   launch_campaign.sh MANIFEST.json [PYTHON]
# The unit name, the total memory cap and the output root come from the manifest. Restarting after a stop or a crash
# resumes: finished tasks are skipped, DQMC walkers continue from their checkpoints, the ledger keeps counting.
#   systemctl --user status <name>      state        journalctl --user -u <name> -f      driver log
#   systemctl --user stop <name>        stop (tasks get SIGTERM, the ledger is saved)
#   python campaign.py MANIFEST.json --status
set -euo pipefail
man="$(readlink -f "$1")"
here="$(cd "$(dirname "$0")" && pwd)"
py="${2:-python3}"
read -r name mem root < <("$py" -c 'import json,os,sys; m=json.load(open(sys.argv[1])); print(m["name"], m["memory_total_GB"], os.path.expanduser(m["root"]))' "$man")
mkdir -p "$root/logs"
systemd-run --user --unit="$name" --collect -p MemoryMax="${mem}G" -p MemorySwapMax=0 \
  -p StandardOutput="append:$root/logs/campaign.log" -p StandardError="append:$root/logs/campaign.log" \
  "$py" "$here/campaign.py" "$man"
echo "started unit $name (MemoryMax ${mem}G); log $root/logs/campaign.log"

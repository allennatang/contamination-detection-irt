#!/usr/bin/env bash
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export TQDM_DISABLE=1
CK=outputs/adapter_seed0_e6
# Score selected checkpoints first.
for pair in "epoch1:176" "epoch3:528" "epoch6:1056" "epoch2:352" "epoch4:704" "epoch5:880"; do
  tag="${pair%%:*}"; step="${pair##*:}"
  echo "=== START ${tag} (checkpoint-${step}) $(date +%H:%M:%S) ==="
  .venv/bin/python scripts/score.py --tag "$tag" --adapter "${CK}/checkpoint-${step}" --force
  echo "=== DONE ${tag} $(date +%H:%M:%S) ==="
done
echo "=== ALL SIX COMPLETE ==="

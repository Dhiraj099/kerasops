#!/usr/bin/env bash
# Grade held-out v2 (103 tasks, 5 gates x 4 backends) from a Kaggle zip.
# usage: scripts/grade_hv2.sh path/to/runs_<TAG>.zip <TAG> [completions tag inside the zip, default TAG]
#   batch zips: runs_r2a_hv2.zip r2a_hv2 | run 3: runs_r3.zip r3_hv2 r3  (grades only r3's held-out v2 rows)
set -euo pipefail
ZIP=$(realpath "$1"); TAG=$2; CTAG=${3:-$2}
ROOT=$(cd "$(dirname "$0")/.." && pwd); PY=${KOPS_PYTHON:-/tmp/agentA/venv/bin/python}
X=$(mktemp -d "/tmp/incoming_${TAG}_XXXX"); unzip -q "$ZIP" -d "$X"
C=$(find "$X" -name "completions_${CTAG}.jsonl" | head -1)
[ -n "$C" ] || { echo "no completions_${CTAG}.jsonl in $ZIP"; find "$X" -type f; exit 1; }
cd "$ROOT"
[ -e "runs/completions_${CTAG}.jsonl" ] && ! cmp -s "$C" "runs/completions_${CTAG}.jsonl" && { echo "runs/completions_${CTAG}.jsonl exists and differs; refusing to overwrite"; exit 1; }
cp "$C" "runs/completions_${CTAG}.jsonl"
"$PY" -I -c "import json,sys,collections; r=[json.loads(l) for l in open(sys.argv[1])]; print(len(r),'rows', dict(collections.Counter(x.get('model') for x in r)), dict(collections.Counter(str(x.get('adapter')) for x in r)))" "runs/completions_${CTAG}.jsonl"
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout_v2.jsonl --completions "runs/completions_${CTAG}.jsonl" \
  --backends numpy,jax,mlx,openvino --out "runs/results_${TAG}.jsonl" 2>&1 | tail -2

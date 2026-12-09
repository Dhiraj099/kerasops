#!/usr/bin/env bash
# Grade one Kaggle generation zip end to end:
#   53 Keras ops   -> keras_test_grader.py (Keras's own tests, numpy/jax/mlx/openvino)
#   128 held-out   -> heldout_eval.py (5 gates x 4 backends against the verified reference)
# usage: scripts/grade_run.sh path/to/runs_<TAG>.zip <TAG> [keras_worktree]
# Runs the two graders in parallel (they use different Keras checkouts). Logs: runs/grade_<TAG>_*.log
set -euo pipefail
ZIP=$(realpath "$1"); TAG=$2
ROOT=$(cd "$(dirname "$0")/.." && pwd); WT=${3:-$ROOT/keras_wt}
PY=${KOPS_PYTHON:-/tmp/agentA/venv/bin/python}
X=$(mktemp -d "/tmp/incoming_${TAG}_XXXX"); unzip -q "$ZIP" -d "$X"
C=$(find "$X" -name "completions_${TAG}.jsonl" | head -1)
[ -n "$C" ] || { echo "no completions_${TAG}.jsonl in $ZIP"; find "$X" -type f; exit 1; }
cp "$C" "$ROOT/runs/completions_${TAG}.jsonl"; echo "completions: $(wc -l < "$ROOT/runs/completions_${TAG}.jsonl") rows"
cd "$ROOT"
"$PY" scripts/keras_test_grader.py grade --repo "$WT" --ids data/collected_ids.txt --tasks data/tasks_eval_v2.jsonl \
  --completions "runs/completions_${TAG}.jsonl" --backends numpy,jax,mlx,openvino --out "runs/results_${TAG}_ops.jsonl" \
  > "runs/grade_${TAG}_ops.log" 2>&1 & P1=$!
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout.jsonl --completions "runs/completions_${TAG}.jsonl" \
  --backends numpy,jax,mlx,openvino --out "runs/results_${TAG}_heldout.jsonl" \
  > "runs/grade_${TAG}_heldout.log" 2>&1 & P2=$!
wait $P1; echo "ops graded: $(wc -l < "runs/results_${TAG}_ops.jsonl") rows"
wait $P2; echo "held-out graded: $(wc -l < "runs/results_${TAG}_heldout.jsonl") rows"

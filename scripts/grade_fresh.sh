#!/usr/bin/env bash
# Fresh real-world test (SELECTION_PROTOCOL_ADDENDUM_7.md): grade every runs/completions_fresh_<tag>.jsonl at
# Keras master a228dc2 with each op's pinned tests (data/tasks_fresh.jsonl), on numpy, jax, mlx and openvino,
# then write runs/fresh_report.{md,json}.
#   needs: a Keras worktree at a228dc2 in master_wt/ (git -C <keras clone> worktree add <kops>/master_wt a228dc2)
#   397B: put runs/completions_ref_qwen3.5_397b_fresh.jsonl in place first; its path-fixed copy is made here.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; PY=${KOPS_PYTHON:-/tmp/agentA/venv/bin/python}
test "$(git -C master_wt rev-parse HEAD)" = a228dc2409c775269bb60ce0f91132c915f03c75 || { echo "master_wt is not at a228dc2"; exit 1; }
"$PY" -I -c "import json,sys; [print(i) for l in open('data/tasks_fresh.jsonl') for i in json.loads(l)['test_ids']]" > runs/fresh_test_ids.txt
if [ -f runs/completions_ref_qwen3.5_397b_fresh.jsonl ]; then
  cp runs/completions_ref_qwen3.5_397b_fresh.jsonl runs/completions_fresh_ref397b.jsonl
  KERAS_BACKEND=numpy PYTHONPATH="$ROOT/master_wt" "$PY" scripts/reference_path_fix.py \
    runs/completions_ref_qwen3.5_397b_fresh.jsonl runs/completions_fresh_ref397b_pathfix.jsonl
fi
for c in runs/completions_fresh_*.jsonl; do
  tag=$(basename "$c" .jsonl); tag=${tag#completions_fresh_}
  out=runs/results_fresh_${tag}.jsonl
  [ -f "$out" ] && [ "$(wc -l < "$out")" -eq 9 ] && { echo "$tag: already graded"; continue; }
  echo "== grading $tag"
  "$PY" scripts/keras_test_grader.py grade --repo master_wt --ids runs/fresh_test_ids.txt --tasks data/tasks_fresh.jsonl \
    --completions "$c" --backends numpy,jax,mlx,openvino --out "$out" --fail-fast > "runs/grade_fresh_${tag}.log" 2>&1
  grep -E "^\w+ +sample" "runs/grade_fresh_${tag}.log" || true
  test -z "$(git -C master_wt status --short)" || { echo "master_wt left modified"; exit 1; }
done
"$PY" scripts/fresh_report.py

#!/usr/bin/env bash
# 27B tier (PHASE2B_SCALING_PROTOCOL.md, section 3): graded exactly like run 4-AD. usage: scripts/grade_27b.sh <base27b|r27b>
# needs runs/completions_<tag>.jsonl (284 rows) from scripts/vast_27b.py; fresh ops: scripts/grade_fresh.sh
set -euo pipefail
T=${1:?usage: grade_27b.sh <base27b|r27b>}
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; PY=${KOPS_PYTHON:-/tmp/agentA/venv/bin/python}
C=runs/completions_${T}.jsonl
test "$(wc -l < $C)" -eq 284 || { echo "$C: expected 284 answers"; exit 1; }
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout_v2.jsonl --completions $C \
  --backends numpy,jax,mlx,openvino --out runs/results_${T}_hv2.jsonl > runs/grade_${T}_hv2.log 2>&1 & P0=$!
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout.jsonl --completions $C \
  --backends numpy,jax,mlx,openvino --out runs/results_${T}_heldout.jsonl > runs/grade_${T}_heldout.log 2>&1 & P2=$!
"$PY" scripts/keras_test_grader.py grade --repo keras_wt --ids data/collected_ids.txt --tasks data/tasks_eval_v2.jsonl \
  --completions $C --backends numpy,jax,mlx,openvino --out runs/results_${T}_ops.jsonl --fail-fast \
  > runs/grade_${T}_ops.log 2>&1 & P1=$!
"$PY" -I -c "import json,sys; [print(l,end='') for l in open(sys.argv[1]) if json.loads(l)['task_id'].startswith('queue:') and json.loads(l)['task_id'].split(':')[1] in ('rgb_to_grayscale','rgb_to_hsv','hsv_to_rgb')]" $C > /tmp/completions_${T}_tfimg.jsonl
KOPS_PYTHON=/tmp/tfvenv/bin/python /tmp/tfvenv/bin/python scripts/keras_test_grader.py grade --repo grade_wt2 --ids runs/tf_reference_check_ids.txt \
  --tasks data/tasks_eval_v2.jsonl --completions /tmp/completions_${T}_tfimg.jsonl --backends numpy,jax,mlx,openvino \
  --out runs/tf_reference_check_${T}.jsonl > runs/grade_${T}_tfref.log 2>&1 & P3=$!
wait $P0 $P1 $P2 $P3
python3 scripts/strict_merge.py --ops runs/results_${T}_ops.jsonl --tf runs/tf_reference_check_${T}.jsonl --out runs/results_${T}_ops_strict.jsonl
"$PY" scripts/op_verifier.py verify --tasks data/tasks_eval_v2.jsonl --completions $C --repo verify_wt \
  --out runs/verifier_retro_${T}.jsonl > runs/verifier_retro_${T}.log 2>&1
echo "held-out v2: $(tail -1 runs/grade_${T}_hv2.log)"; echo "held-out v1: $(tail -1 runs/grade_${T}_heldout.log)"
echo "verifier: $(tail -1 runs/verifier_retro_${T}.log)"; echo "GRADE 27B ${T} DONE"
# Control (PHASE2B_SCALING_PROTOCOL.md, section 3): base 27B with only its function paths fixed, graded the same way.
if [ "$T" = base27b ]; then
  KERAS_BACKEND=numpy PYTHONPATH=${KOPS_KERAS_DIR:-/tmp/kops_keras_5c5480d819bb} "$PY" scripts/reference_path_fix.py \
    runs/completions_base27b.jsonl runs/completions_base27b_pathfix.jsonl
  KERAS_BACKEND=numpy PYTHONPATH=${KOPS_KERAS_DIR:-/tmp/kops_keras_5c5480d819bb} "$PY" scripts/reference_path_fix.py \
    runs/completions_fresh_base27b.jsonl runs/completions_fresh_base27b_pathfix.jsonl 2>/dev/null || true
  "$0" base27b_pathfix
fi

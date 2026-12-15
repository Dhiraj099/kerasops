#!/usr/bin/env bash
# Run 4-AD (SELECTION_PROTOCOL_ADDENDUM_6.md, section 5): graded exactly like run 3.
# usage: scripts/grade_4ad.sh   (needs runs/completions_r4ad.jsonl from kaggle_batch_4ad.ipynb)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; PY=${KOPS_PYTHON:-/tmp/agentA/venv/bin/python}
C=runs/completions_r4ad.jsonl
test "$(wc -l < $C)" -eq 284 || { echo "$C: expected 284 answers"; exit 1; }
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout_v2.jsonl --completions $C \
  --backends numpy,jax,mlx,openvino --out runs/results_r4ad_hv2.jsonl > runs/grade_r4ad_hv2.log 2>&1 & P0=$!
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout.jsonl --completions $C \
  --backends numpy,jax,mlx,openvino --out runs/results_r4ad_heldout.jsonl > runs/grade_r4ad_heldout.log 2>&1 & P2=$!
"$PY" scripts/keras_test_grader.py grade --repo keras_wt --ids data/collected_ids.txt --tasks data/tasks_eval_v2.jsonl \
  --completions $C --backends numpy,jax,mlx,openvino --out runs/results_r4ad_ops.jsonl --fail-fast \
  > runs/grade_r4ad_ops.log 2>&1 & P1=$!
"$PY" -I -c "import json,sys; [print(l,end='') for l in open(sys.argv[1]) if json.loads(l)['task_id'].startswith('queue:') and json.loads(l)['task_id'].split(':')[1] in ('rgb_to_grayscale','rgb_to_hsv','hsv_to_rgb')]" $C > /tmp/completions_r4ad_tfimg.jsonl
KOPS_PYTHON=/tmp/tfvenv/bin/python /tmp/tfvenv/bin/python scripts/keras_test_grader.py grade --repo grade_wt2 --ids runs/tf_reference_check_ids.txt \
  --tasks data/tasks_eval_v2.jsonl --completions /tmp/completions_r4ad_tfimg.jsonl --backends numpy,jax,mlx,openvino \
  --out runs/tf_reference_check_r4ad.jsonl > runs/grade_r4ad_tfref.log 2>&1 & P3=$!
wait $P0 $P1 $P2 $P3
python3 scripts/strict_merge.py --ops runs/results_r4ad_ops.jsonl --tf runs/tf_reference_check_r4ad.jsonl --out runs/results_r4ad_ops_strict.jsonl
"$PY" scripts/op_verifier.py verify --tasks data/tasks_eval_v2.jsonl --completions $C --repo verify_wt \
  --out runs/verifier_retro_r4ad.jsonl > runs/verifier_retro_r4ad.log 2>&1
echo "held-out v2: $(tail -1 runs/grade_r4ad_hv2.log)"; echo "held-out v1: $(tail -1 runs/grade_r4ad_heldout.log)"
echo "verifier: $(tail -1 runs/verifier_retro_r4ad.log)"; echo "GRADE 4AD DONE"

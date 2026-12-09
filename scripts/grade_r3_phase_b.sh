#!/usr/bin/env bash
# Run 3, phase B: everything except held-out v2. Only after SELECTION_RESULT_2.md is committed (addendum 2).
# usage: scripts/grade_r3_phase_b.sh   (needs runs/completions_r3.jsonl from grade_hv2.sh runs_r3.zip r3_hv2 r3)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; PY=${KOPS_PYTHON:-/tmp/agentA/venv/bin/python}
git log --format=%h -1 -- SELECTION_RESULT_2.md | grep -q . || { echo "SELECTION_RESULT_2.md is not committed yet"; exit 1; }
"$PY" scripts/keras_test_grader.py grade --repo keras_wt --ids data/collected_ids.txt --tasks data/tasks_eval_v2.jsonl \
  --completions runs/completions_r3.jsonl --backends numpy,jax,mlx,openvino --out runs/results_r3_ops.jsonl \
  > runs/grade_r3_ops.log 2>&1 & P1=$!
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout.jsonl --completions runs/completions_r3.jsonl \
  --backends numpy,jax,mlx,openvino --out runs/results_r3_heldout.jsonl > runs/grade_r3_heldout.log 2>&1 & P2=$!
"$PY" -I -c "import json,sys; [print(l,end='') for l in open(sys.argv[1]) if json.loads(l)['task_id'].split(':')[1] in ('rgb_to_grayscale','rgb_to_hsv','hsv_to_rgb') and json.loads(l)['task_id'].startswith('queue:')]" runs/completions_r3.jsonl > /tmp/completions_r3_tfimg.jsonl
KOPS_PYTHON=/tmp/tfvenv/bin/python /tmp/tfvenv/bin/python scripts/keras_test_grader.py grade --repo grade_wt2 --ids runs/tf_reference_check_ids.txt \
  --tasks data/tasks_eval_v2.jsonl --completions /tmp/completions_r3_tfimg.jsonl --backends numpy,jax,mlx,openvino \
  --out runs/tf_reference_check_r3.jsonl > runs/grade_r3_tfref.log 2>&1 & P3=$!
"$PY" scripts/op_verifier.py verify --tasks data/tasks_eval_v2.jsonl --completions runs/completions_r3.jsonl --repo verify_wt \
  --out runs/verifier_retro_r3.jsonl > runs/verifier_retro_r3.log 2>&1 & P4=$!
wait $P1 $P2 $P3 $P4
python3 scripts/strict_merge.py --ops runs/results_r3_ops.jsonl --tf runs/tf_reference_check_r3.jsonl --out runs/results_r3_ops_strict.jsonl
echo "held-out v1: $(tail -1 runs/grade_r3_heldout.log)"; echo "verifier: $(tail -1 runs/verifier_retro_r3.log)"

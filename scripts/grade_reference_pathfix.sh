#!/usr/bin/env bash
# Post hoc (not pre-registered; REFERENCE_RESULT.md): grade the large-model reference with only its function paths
# fixed, the same way as the as-asked answers, except that the Keras-test grader runs with --fail-fast from the
# first op (pass/fail is unaffected: a pass needs every backend).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; PY=${KOPS_PYTHON:-/tmp/agentA/venv/bin/python}
KERAS_BACKEND=numpy PYTHONPATH=${KOPS_KERAS_DIR:-/tmp/kops_keras_5c5480d819bb} "$PY" scripts/reference_path_fix.py \
  runs/completions_ref_qwen3.5_397b.jsonl runs/completions_ref_pathfix.jsonl
C=runs/completions_ref_pathfix.jsonl
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout_v2.jsonl --completions $C \
  --backends numpy,jax,mlx,openvino --out runs/results_ref_pathfix_hv2.jsonl > runs/grade_ref_pathfix_hv2.log 2>&1
"$PY" scripts/keras_test_grader.py grade --repo keras_wt --ids data/collected_ids.txt --tasks data/tasks_eval_v2.jsonl \
  --completions $C --backends numpy,jax,mlx,openvino --out runs/results_ref_pathfix_ops.jsonl --fail-fast \
  > runs/grade_ref_pathfix_ops.log 2>&1
"$PY" -I -c "import json,sys; [print(l,end='') for l in open(sys.argv[1]) if json.loads(l)['task_id'].startswith('queue:') and json.loads(l)['task_id'].split(':')[1] in ('rgb_to_grayscale','rgb_to_hsv','hsv_to_rgb')]" $C > /tmp/completions_ref_pathfix_tfimg.jsonl
KOPS_PYTHON=/tmp/tfvenv/bin/python /tmp/tfvenv/bin/python scripts/keras_test_grader.py grade --repo grade_wt2 --ids runs/tf_reference_check_ids.txt \
  --tasks data/tasks_eval_v2.jsonl --completions /tmp/completions_ref_pathfix_tfimg.jsonl --backends numpy,jax,mlx,openvino \
  --out runs/tf_reference_check_ref_pathfix.jsonl > runs/grade_ref_pathfix_tfref.log 2>&1
python3 scripts/strict_merge.py --ops runs/results_ref_pathfix_ops.jsonl --tf runs/tf_reference_check_ref_pathfix.jsonl --out runs/results_ref_pathfix_ops_strict.jsonl
"$PY" scripts/op_verifier.py verify --tasks data/tasks_eval_v2.jsonl --completions $C --repo verify_wt \
  --out runs/verifier_retro_ref_pathfix.jsonl > runs/verifier_retro_ref_pathfix.log 2>&1

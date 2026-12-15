#!/usr/bin/env bash
# POSTHOC_PLAN_2.md: (1) base 4B with function paths fixed; (2) Adaptive Data rejected rewrites with paths fixed.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; PY=${KOPS_PYTHON:-/tmp/agentA/venv/bin/python}
KD=${KOPS_KERAS_DIR:-/tmp/kops_keras_5c5480d819bb}
# (1) base 4B: the 53 recorded greedy answers, then the path fix
"$PY" -I -c "
import json,sys
ids={json.loads(l)['task_id'] for l in open('data/tasks_eval_v2.jsonl')}
seen=set()
with open('runs/completions_base4b_53.jsonl','w') as f:
    for src in ('runs/completions_base.jsonl','runs/completions_base_new.jsonl'):
        for l in open(src):
            r=json.loads(l)
            if r['task_id'] in ids and r.get('sample_id',0)==0 and r['task_id'] not in seen:
                seen.add(r['task_id']); f.write(l if l.endswith('\n') else l+'\n')
print(len(seen),'base answers')"
KERAS_BACKEND=numpy PYTHONPATH=$KD "$PY" scripts/reference_path_fix.py runs/completions_base4b_53.jsonl runs/completions_base4b_pathfix.jsonl
KERAS_BACKEND=numpy PYTHONPATH=$KD "$PY" scripts/reference_path_fix.py runs/completions_base4b_hv2.jsonl runs/completions_base4b_hv2_pathfix.jsonl
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout_v2.jsonl --completions runs/completions_base4b_hv2_pathfix.jsonl \
  --backends numpy,jax,mlx,openvino --out runs/results_base4b_pathfix_hv2.jsonl > runs/grade_base4b_pathfix_hv2.log 2>&1
"$PY" scripts/keras_test_grader.py grade --repo keras_wt --ids data/collected_ids.txt --tasks data/tasks_eval_v2.jsonl \
  --completions runs/completions_base4b_pathfix.jsonl --backends numpy,jax,mlx,openvino --out runs/results_base4b_pathfix_ops.jsonl \
  --fail-fast > runs/grade_base4b_pathfix_ops.log 2>&1
"$PY" -I -c "import json,sys; [print(l,end='') for l in open(sys.argv[1]) if json.loads(l)['task_id'].startswith('queue:') and json.loads(l)['task_id'].split(':')[1] in ('rgb_to_grayscale','rgb_to_hsv','hsv_to_rgb')]" runs/completions_base4b_pathfix.jsonl > /tmp/completions_base4b_pathfix_tfimg.jsonl
KOPS_PYTHON=/tmp/tfvenv/bin/python /tmp/tfvenv/bin/python scripts/keras_test_grader.py grade --repo grade_wt2 --ids runs/tf_reference_check_ids.txt \
  --tasks data/tasks_eval_v2.jsonl --completions /tmp/completions_base4b_pathfix_tfimg.jsonl --backends numpy,jax,mlx,openvino \
  --out runs/tf_reference_check_base4b_pathfix.jsonl > runs/grade_base4b_pathfix_tfref.log 2>&1
python3 scripts/strict_merge.py --ops runs/results_base4b_pathfix_ops.jsonl --tf runs/tf_reference_check_base4b_pathfix.jsonl --out runs/results_base4b_pathfix_ops_strict.jsonl
"$PY" scripts/op_verifier.py verify --tasks data/tasks_eval_v2.jsonl --completions runs/completions_base4b_pathfix.jsonl --repo verify_wt \
  --out runs/verifier_retro_base4b_pathfix.jsonl > runs/verifier_retro_base4b_pathfix.log 2>&1
echo "PLAN2 PART 1 DONE"
# (2) Adaptive Data: rewrite only enhanced_completion, then the unchanged checker
KERAS_BACKEND=numpy PYTHONPATH=$KD "$PY" scripts/reference_path_fix.py data/adaptive_pilot_831aaf21.jsonl runs/adaptive_pilot_pathfix.jsonl enhanced_completion
"$PY" scripts/verify_adapted.py --adapted runs/adaptive_pilot_pathfix.jsonl --out runs/adaptive_pilot_check_pathfix.jsonl > runs/adaptive_pilot_check_pathfix.log 2>&1
echo "PLAN2 PART 2 DONE"

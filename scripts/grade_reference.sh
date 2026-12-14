#!/usr/bin/env bash
# Grade the large-model reference (SELECTION_PROTOCOL_ADDENDUM_5.md) exactly as run 3 was graded:
#   53 Keras ops (Keras's tests, 4 backends) + the 3 TF-referenced tests (strict) + the frozen verifier,
#   and held-out v2 (our 5 checks, 4 backends).
# usage: scripts/grade_reference.sh runs/completions_ref_<model>.jsonl
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; PY=${KOPS_PYTHON:-/tmp/agentA/venv/bin/python}
C=$1; TAG=ref
git log --format=%h -1 -- SELECTION_PROTOCOL_ADDENDUM_5.md | grep -q . || { echo "addendum 5 is not committed"; exit 1; }
"$PY" -I -c "import json,sys,collections; r=[json.loads(l) for l in open(sys.argv[1])]; print(len(r),'rows', dict(collections.Counter(x.get('model') for x in r)), 'cut off:', sum(x.get('finish_reason')=='length' for x in r), 'reasoning_effort:', dict(collections.Counter(str(x.get('reasoning_effort')) for x in r)))" "$C"
"$PY" scripts/keras_test_grader.py grade --repo keras_wt --ids data/collected_ids.txt --tasks data/tasks_eval_v2.jsonl \
  --completions "$C" --backends numpy,jax,mlx,openvino --out runs/results_${TAG}_ops.jsonl \
  > runs/grade_${TAG}_ops.log 2>&1 & P1=$!
"$PY" scripts/heldout_eval.py grade --tasks data/tasks_heldout_v2.jsonl --completions "$C" \
  --backends numpy,jax,mlx,openvino --out runs/results_${TAG}_hv2.jsonl > runs/grade_${TAG}_hv2.log 2>&1 & P2=$!
"$PY" -I -c "import json,sys; [print(l,end='') for l in open(sys.argv[1]) if json.loads(l)['task_id'].startswith('queue:') and json.loads(l)['task_id'].split(':')[1] in ('rgb_to_grayscale','rgb_to_hsv','hsv_to_rgb')]" "$C" > /tmp/completions_${TAG}_tfimg.jsonl
KOPS_PYTHON=/tmp/tfvenv/bin/python /tmp/tfvenv/bin/python scripts/keras_test_grader.py grade --repo grade_wt2 --ids runs/tf_reference_check_ids.txt \
  --tasks data/tasks_eval_v2.jsonl --completions /tmp/completions_${TAG}_tfimg.jsonl --backends numpy,jax,mlx,openvino \
  --out runs/tf_reference_check_${TAG}.jsonl > runs/grade_${TAG}_tfref.log 2>&1 & P3=$!
"$PY" scripts/op_verifier.py verify --tasks data/tasks_eval_v2.jsonl --completions "$C" --repo verify_wt \
  --out runs/verifier_retro_${TAG}.jsonl > runs/verifier_retro_${TAG}.log 2>&1 & P4=$!
wait $P1 $P2 $P3 $P4
python3 scripts/strict_merge.py --ops runs/results_${TAG}_ops.jsonl --tf runs/tf_reference_check_${TAG}.jsonl --out runs/results_${TAG}_ops_strict.jsonl
echo "held-out v2: $(tail -1 runs/grade_${TAG}_hv2.log)"; echo "verifier: $(tail -1 runs/verifier_retro_${TAG}.log)"

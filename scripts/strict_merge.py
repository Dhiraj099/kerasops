"""Strict Keras-op results: add the TF-referenced image tests that Keras's TF-free selection skips.

keras_test_grader.py runs Keras's tests without TensorFlow, so three image-op correctness tests that use
`tf.image` as their reference are skipped (runs/tf_reference_check_ids.txt). They are re-run with
TensorFlow installed (same grader, --ids runs/tf_reference_check_ids.txt, a TF venv) into
runs/tf_reference_check_<tag>.jsonl. An op passes strictly only if it passes both.

  python strict_merge.py --ops ../runs/results_<tag>_ops.jsonl --tf ../runs/tf_reference_check_<tag>.jsonl \
      --out ../runs/results_<tag>_ops_strict.jsonl
"""
import argparse
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ops", required=True)
    p.add_argument("--tf", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    tf = {(r["task_id"], r.get("sample_id", 0)): r for r in map(json.loads, open(a.tf))}
    n_tf_fail = 0
    with open(a.out, "w") as f:
        for r in map(json.loads, open(a.ops)):
            t = tf.get((r["task_id"], r.get("sample_id", 0)))
            if t is not None:
                ok = bool(t.get("passed_tests"))
                r["tf_reference_test_passed"] = ok
                if r["passed"] and not ok:
                    r["passed"] = False
                    r["category"] = "tf_reference_failure"
                    n_tf_fail += 1
            f.write(json.dumps(r) + "\n")
    print(f"strict: {n_tf_fail} op(s) lost to the TF-referenced tests; wrote {a.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Adaption SFT + DPO Dataset Schema Builder & Execution-Verified Failure Miner.

Prepares Adaption-ready datasets for Qwen/Qwen3.5-4B (which supports SFT, DPO
via `training_method="alignment"`, and `reasoning=True`):
  1. Formats structured <spec> + ```python``` completions so BOTH Adaption's
     AutoScientist AI judge and our 5-gate execution oracle score cleanly.
  2. Enforces zero op-name leakage between training and held-out eval sets.
  3. Pairs verified `chosen` implementations with real base-model `rejected`
     failures mined via `keras_op_verifier.py` (NaN grads, x.shape bugs,
     public keras.ops violations, wrong dtype promotion).
  4. Exports CSV/JSONL compatible with Adaption `processing_mode="raw"` so
     AutoScientist never paraphrases or corrupts Python syntax.

Usage:
  python3 dataset_schema_and_dpo.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set


SYSTEM_RULES = (
    "You are a Keras 3 core maintainer writing backend-agnostic op fallbacks "
    "under `keras/src/ops/`.\n"
    "Hard rules:\n"
    "1. Implement private helper `def _<op_name>(...):` that starts with "
    "`if not config._use_backend_agnostic_ops() and hasattr(backend.ops.<module>, \"<op_name>\"):` "
    "returning the native `backend.ops.<module>.<op_name>(...)`, then the fallback.\n"
    "2. In the fallback call ONLY `backend.ops.*` (e.g. `backend.ops.cast`, `backend.ops.convert_to_tensor`, "
    "`backend.ops.numpy.where`) or sibling `_<dep>()` helpers. Never import "
    "numpy/jax/torch/tensorflow/mlx/openvino and never call public `ops.*` / `keras.ops`.\n"
    "3. Shapes: `len(x.shape)` for rank is fine; use `backend.ops.shape(x)` for sizes that may be dynamic. "
    "Avoid data-dependent output shapes (`nonzero`, unsized `unique`) so JIT and symbolic tracing work.\n"
    "4. Follow Keras dtype rules: start with `x = backend.ops.convert_to_tensor(x)`; for float-valued ops use "
    "`dtypes.promote_to_float_dtype(x.dtype)` (ints -> floatx, keeps float16/bfloat16/float64); for multi-input "
    "ops use `dtypes.result_type(...)`. Match the native op's output dtype.\n"
    "5. Guard divisions/roots/logs with a double `where` so gradients at boundary points (e.g. `x = 0`) are not NaN.\n"
    "6. Names already in scope: `backend`, `config`, `dtypes`, `standardize_dtype`, `result_type`, "
    "`canonicalize_axis`, `canonicalize_axes`, `python_math` (stdlib math), `builtins`, and existing `_<op>()` helpers.\n"
    "7. Output a concise `<spec>...</spec>` block (dtype, JIT/symbolic plan, autodiff/edge-case guards) "
    "followed by a single ```python``` code block."
)


@dataclass
class OpExample:
    op_name: str
    module: str  # e.g. "numpy", "nn", "linalg", "math", "image"
    signature: str
    docstring: str
    spec_plan: str
    verified_code: str
    source: str  # "gold_keras_commit" | "synthetic_numpy_decomp"
    split: str = "train"  # "train" | "eval_recent_gold" | "eval_queue"
    reference_impl: str = ""  # numpy-backend implementation (keras/src/backend/numpy/ops/<module>.py), optional


def build_prompt(ex: OpExample) -> str:
    return (
        f"{SYSTEM_RULES}\n\n"
        f"Target module: `keras/src/ops/{ex.module}.py`\n"
        f"Signature: `def _{ex.op_name}({ex.signature}):`\n"
        f"Behavior:\n{ex.docstring.strip()}\n\n"
        + (f"Reference (NumPy backend implementation, `keras/src/backend/numpy/ops/{ex.module}.py`):\n"
           f"```python\n{ex.reference_impl.strip()}\n```\n\n" if ex.reference_impl.strip() else "")
        + f"Write the `<spec>` plan and backend-agnostic `_{ex.op_name}` implementation."
    )


def build_completion(ex: OpExample) -> str:
    return f"<spec>\n{ex.spec_plan.strip()}\n</spec>\n\n```python\n{ex.verified_code.strip()}\n```"


def assert_no_leakage(
    train_examples: Sequence[OpExample],
    eval_examples: Sequence[OpExample],
) -> None:
    train_ops: Set[str] = {e.op_name.lower() for e in train_examples}
    eval_ops: Set[str] = {e.op_name.lower() for e in eval_examples}
    overlap = sorted(train_ops & eval_ops)
    if overlap:
        raise ValueError(f"Data leakage detected! Ops in both train and eval: {overlap}")


def export_sft_csv(examples: Sequence[OpExample], out_path: Path) -> int:
    """Exports Adaption raw-mode CSV with exact `prompt` and `completion` columns."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["prompt", "completion", "op_name", "module", "source"],
        )
        writer.writeheader()
        for ex in examples:
            writer.writerow({
                "prompt": build_prompt(ex),
                "completion": build_completion(ex),
                "op_name": ex.op_name,
                "module": ex.module,
                "source": ex.source,
            })
    return len(examples)


def export_dpo_csv(
    pairs: Sequence[Dict[str, Any]],
    out_path: Path,
) -> int:
    """
    Exports Adaption alignment (`SFT -> DPO`) CSV with `prompt`, `chosen`, `rejected`.
    Each pair dict must include: prompt, chosen, rejected, op_name, failure_category.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["prompt", "chosen", "rejected", "op_name", "failure_category"],
        )
        writer.writeheader()
        for row in pairs:
            writer.writerow({
                "prompt": row["prompt"],
                "chosen": row["chosen"],
                "rejected": row["rejected"],
                "op_name": row.get("op_name", ""),
                "failure_category": row.get("failure_category", "unknown"),
            })
    return len(pairs)


def mine_dpo_pairs_from_eval_log(
    gold_by_op: Dict[str, OpExample],
    model_eval_records: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Converts failed base-model generations (scored by keras_op_verifier.py)
    into execution-grounded DPO preference pairs.
    """
    pairs: List[Dict[str, Any]] = []
    for rec in model_eval_records:
        if rec.get("passed", False):
            continue
        op_name = rec["op_name"]
        if op_name not in gold_by_op:
            continue
        gold = gold_by_op[op_name]
        rejected = rec.get("raw_output", "").strip()
        if not rejected:
            continue
        pairs.append({
            "prompt": build_prompt(gold),
            "chosen": build_completion(gold),
            "rejected": rejected,
            "op_name": op_name,
            "failure_category": rec.get("failure_category", "unknown"),
        })
    return pairs


def _run_self_test() -> int:
    import tempfile

    train_ex = [
        OpExample(
            op_name="sinc",
            module="numpy",
            signature="x",
            docstring="Return the normalized sinc function: sin(pi * x) / (pi * x), with sinc(0) = 1.",
            spec_plan=(
                "- Dtype: promote via dtypes.result_type(x.dtype, float); preserve fp16/bf16/fp32/fp64.\n"
                "- Symbolic/JIT: purely elementwise, no x.shape or dynamic ops.\n"
                "- Autodiff: double-where guard on x == 0 so gradient at 0 is finite (not NaN)."
            ),
            verified_code=(
                'def _sinc(x):\n'
                '    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sinc"):\n'
                '        return backend.ops.numpy.sinc(x)\n'
                '    x = backend.ops.convert_to_tensor(x)\n'
                '    dtype = dtypes.result_type(x.dtype, float)\n'
                '    x = backend.ops.cast(x, dtype)\n'
                '    pi_x = backend.ops.numpy.multiply(x, 3.141592653589793)\n'
                '    is_zero = backend.ops.numpy.equal(x, 0)\n'
                '    safe_pi_x = backend.ops.numpy.where(is_zero, 1.0, pi_x)\n'
                '    return backend.ops.numpy.where(\n'
                '        is_zero,\n'
                '        backend.ops.numpy.ones_like(x),\n'
                '        backend.ops.numpy.divide(backend.ops.numpy.sin(safe_pi_x), safe_pi_x),\n'
                '    )'
            ),
            source="synthetic_numpy_decomp",
            split="train",
        )
    ]
    eval_ex = [
        OpExample(
            op_name="kron",
            module="numpy",
            signature="x1, x2",
            docstring="Kronecker product of two arrays.",
            spec_plan="- Dtype: result_type(x1.dtype, x2.dtype).",
            verified_code="def _kron(x1, x2): pass",
            source="eval_queue",
            split="eval_queue",
        )
    ]
    assert_no_leakage(train_ex, eval_ex)

    fake_eval_log = [
        {
            "op_name": "sinc",
            "passed": False,
            "failure_category": "autodiff_nan_or_error",
            "raw_output": "```python\ndef _sinc(x):\n    return backend.ops.numpy.where(x == 0, 1.0, backend.ops.numpy.sin(x)/x)\n```",
        }
    ]
    pairs = mine_dpo_pairs_from_eval_log({e.op_name: e for e in train_ex}, fake_eval_log)
    assert len(pairs) == 1 and pairs[0]["failure_category"] == "autodiff_nan_or_error"

    with tempfile.TemporaryDirectory() as tmp:
        n_sft = export_sft_csv(train_ex, Path(tmp) / "sft.csv")
        n_dpo = export_dpo_csv(pairs, Path(tmp) / "dpo.csv")
        assert n_sft == 1 and n_dpo == 1

    print("[PASS] dataset_schema_and_dpo.py self-test succeeded (leakage check + SFT/DPO export verified).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Adaption SFT/DPO datasets for Keras backend-agnostic ops.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test.")
    args = parser.parse_args()
    if args.self_test:
        return _run_self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
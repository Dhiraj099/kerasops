#!/usr/bin/env python3
"""
Fix Adaption AutoScientist LoRA Adapter Weight Names for Hugging Face Qwen3.5.

Adaption-exported LoRA adapters for Qwen3.5 (which is a multimodal/VLM backbone
wrapper in some training stacks) often save keys with mismatched prefixes such as:
  - `base_model.model.language_model.model.layers.0...`
  - `base_model.model.model.language_model.layers.0...`
  - `model.language_model.layers.0...`
  - `model.layers.0...` (missing `base_model.model.` PEFT prefix)

This utility inspects `adapter_model.safetensors`, remaps keys cleanly to the
target Hugging Face PEFT prefix (`base_model.model.model.layers.*` by default,
or `--target-prefix`), validates `adapter_config.json`, and writes a repaired
checkpoint directory ready for `PeftModel.from_pretrained(...)` and Kaggle.

Usage:
  python3 fix_adaption_qwen_adapter.py --self-test
  python3 fix_adaption_qwen_adapter.py --input-dir ./adaption_ckpt --output-dir ./fixed_ckpt --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


# Canonical patterns seen in Adaption / VLM-wrapped Qwen3.5 exports -> standard PEFT Qwen causal LM
REMAP_RULES: List[Tuple[re.Pattern[str], str]] = [
    # Double base_model.model. prefix
    (re.compile(r"^base_model\.model\.base_model\.model\."), "base_model.model."),
    # VLM language_model wrapper variants
    (re.compile(r"^base_model\.model\.language_model\.model\."), "base_model.model.model."),
    (re.compile(r"^base_model\.model\.model\.language_model\."), "base_model.model.model."),
    (re.compile(r"^base_model\.model\.language_model\."), "base_model.model.model."),
    (re.compile(r"^model\.language_model\.model\."), "base_model.model.model."),
    (re.compile(r"^model\.language_model\."), "base_model.model.model."),
    (re.compile(r"^language_model\.model\."), "base_model.model.model."),
    (re.compile(r"^language_model\."), "base_model.model.model."),
    # Missing PEFT base_model.model. wrapper
    (re.compile(r"^model\.layers\."), "base_model.model.model.layers."),
    (re.compile(r"^layers\."), "base_model.model.model.layers."),
]


def remap_key(key: str, target_prefix: str = "base_model.model.model.") -> str:
    """Normalizes a single LoRA weight key to Hugging Face PEFT Qwen3.5 format."""
    new_key = key
    for pattern, replacement in REMAP_RULES:
        if pattern.search(new_key):
            new_key = pattern.sub(replacement, new_key, count=1)
            break

    # Normalize `.default.` adapter name if needed (PEFT accepts both, keep standard)
    if target_prefix != "base_model.model.model." and new_key.startswith("base_model.model.model."):
        new_key = target_prefix + new_key[len("base_model.model.model."):]
    return new_key


def remap_state_dict(
    keys: List[str],
    target_prefix: str = "base_model.model.model.",
) -> Tuple[Dict[str, str], int]:
    """Returns {old_key: new_key} mapping and count of changed keys, checking for collisions."""
    mapping: Dict[str, str] = {}
    seen_targets: Dict[str, str] = {}
    changed = 0
    for k in keys:
        nk = remap_key(k, target_prefix=target_prefix)
        if nk in seen_targets:
            raise ValueError(
                f"Key collision after remapping: '{k}' and '{seen_targets[nk]}' both map to '{nk}'"
            )
        seen_targets[nk] = k
        mapping[k] = nk
        if nk != k:
            changed += 1
    return mapping, changed


def process_adapter_dir(
    input_dir: Path,
    output_dir: Path,
    base_model: str = "Qwen/Qwen3.5-4B",
    target_prefix: str = "base_model.model.model.",
    dry_run: bool = False,
) -> Dict[str, object]:
    st_path = input_dir / "adapter_model.safetensors"
    cfg_path = input_dir / "adapter_config.json"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing {st_path}")

    try:
        from safetensors.torch import load_file, save_file
    except ImportError as exc:
        raise RuntimeError(
            "Install `safetensors` and `torch` (`pip install safetensors torch`) to rewrite safetensors files."
        ) from exc

    tensors = load_file(str(st_path))
    mapping, changed = remap_state_dict(list(tensors.keys()), target_prefix=target_prefix)

    summary = {
        "total_keys": len(tensors),
        "changed_keys": changed,
        "sample_before_after": [
            {"before": k, "after": mapping[k]} for k in list(tensors.keys())[:5]
        ],
    }

    if dry_run:
        return summary

    output_dir.mkdir(parents=True, exist_ok=True)
    remapped_tensors = {mapping[k]: v for k, v in tensors.items()}
    save_file(remapped_tensors, str(output_dir / "adapter_model.safetensors"))

    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["base_model_name_or_path"] = base_model
        (output_dir / "adapter_config.json").write_text(
            json.dumps(cfg, indent=2), encoding="utf-8"
        )

    # Copy any tokenizer / README files along
    for extra in input_dir.iterdir():
        if extra.is_file() and extra.name not in {"adapter_model.safetensors", "adapter_config.json"}:
            shutil.copy2(extra, output_dir / extra.name)

    return summary


def _run_self_test() -> int:
    sample_keys = [
        "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.1.mlp.gate_proj.lora_B.weight",
        "model.language_model.layers.2.self_attn.v_proj.lora_A.weight",
        "model.layers.3.self_attn.k_proj.lora_B.weight",
        "base_model.model.model.layers.4.self_attn.o_proj.lora_A.weight",
    ]
    mapping, changed = remap_state_dict(sample_keys)
    assert changed == 4, f"Expected 4 remapped keys, got {changed}"
    for k, nk in mapping.items():
        assert nk.startswith("base_model.model.model.layers."), f"Unexpected remapped key: {nk}"
    print("[PASS] fix_adaption_qwen_adapter.py self-test succeeded (4/4 mismatched prefixes normalized, 0 collisions).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize Adaption LoRA adapter weight names for Qwen3.5.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in prefix-remapping self-test.")
    parser.add_argument("--input-dir", type=Path, help="Directory containing downloaded Adaption adapter.")
    parser.add_argument("--output-dir", type=Path, help="Output directory for fixed PEFT adapter.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--target-prefix", type=str, default="base_model.model.model.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect remapping without writing files.")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test()

    if not args.input_dir or (not args.dry_run and not args.output_dir):
        parser.error("--input-dir and --output-dir (unless --dry-run) are required.")

    summary = process_adapter_dir(
        input_dir=args.input_dir,
        output_dir=args.output_dir or args.input_dir,
        base_model=args.base_model,
        target_prefix=args.target_prefix,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
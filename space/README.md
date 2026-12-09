---
title: KerasOps Verifier
emoji: 🧪
colorFrom: red
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Check a Keras backend-agnostic op helper with Keras's tests
---

# KerasOps Verifier

Paste a backend-agnostic `_<op>()` helper for a Keras op (or a full model answer with a ```python block)
and the Space checks it the way the KerasOps evaluation does:

1. **Gate 1 (contract lint):** private `_<op>` helper, the `config._use_backend_agnostic_ops()` dispatch guard,
   only `backend.ops.*` calls, no imports, no public `keras.ops`, no data-dependent shapes.
2. **Keras's own tests** for that op, on the numpy and jax backends (CPU), with the backend-agnostic path
   forced on, after splicing the helper into a checkout of Keras pinned at
   `5c5480d819bbc0d9c300b1593c6e22b9f9b3337e`.

The full evaluation also runs mlx and openvino; this Space uses numpy and jax to stay fast on CPU
(about 10-20 s per check). Pasted code that tries to import modules or reach the system is blocked before it runs.

**Examples tab:** the base model's answers for the 53 eval ops with their recorded grades
(and, once added, the trained model's answers).

Part of KerasOps, built for the Adaption "Adaptive Intelligence Challenge". Links to the model, dataset and code
repositories are on the About tab.

Repository links: set Space variables `KOPS_MODEL_URL`, `KOPS_DATASET_URL` and `KOPS_CODE_URL` (Settings -> Variables).

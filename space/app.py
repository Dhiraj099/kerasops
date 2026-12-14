"""KerasOps Verifier: Gradio UI for a CPU-only Hugging Face Space.

All verification logic lives in verify_core.py (importable without gradio); this
file only builds the interface. No model inference runs in the Space.
"""
import os
import traceback

import gradio as gr

import presets
import verify_core as vc

vc.ensure_keras_background()  # clone Keras @ pinned commit while the UI starts

EXAMPLES = vc.load_examples()
SRC_LABELS = {key: src[0] for key, src in vc.SOURCES.items()}  # "Base Qwen3.5-4B", "Run 3 (selected adapter)"
SRC_KEYS = {label: key for key, label in SRC_LABELS.items()}
SRC_BASE, SRC_R3 = SRC_LABELS["base"], SRC_LABELS["r3"]
DEFAULT_OP = "hypot" if "hypot" in vc.TASKS_BY_OP else vc.TASKS[0]["op"]

MODEL_REPO_URL = os.environ.get("KOPS_MODEL_URL", "https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora")
DATASET_REPO_URL = os.environ.get("KOPS_DATASET_URL", "https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops")
# code lives in the dataset repo; a separate code repo (e.g. GitHub) is shown only if KOPS_CODE_URL is set
CODE_REPO_URL = os.environ.get("KOPS_CODE_URL", DATASET_REPO_URL)

PLACEHOLDER = '''# Paste a `_<op>()` helper, or a full model answer (<spec> + ```python block).
# Example shape:
def _sinc(x):
    if not config._use_backend_agnostic_ops() and hasattr(
        backend.ops.numpy, "sinc"
    ):
        return backend.ops.numpy.sinc(x)
    ...
'''


# ------------------------------------------------------------------ helpers
def status_md():
    s = vc.setup_status()
    if s["ready"]:
        return f"Keras checkout: ready at `{s['commit'][:9]}`. Backends: numpy, jax (CPU)."
    if s["error"]:
        return f"Keras checkout: **failed**: `{s['error'][:300]}` (it is retried on the next Verify)."
    return f"Keras checkout: {s['message']} (first Verify waits for it)."


def status_tick():
    return status_md(), gr.Timer(active=not vc.setup_status()["ready"])


def op_info(op):
    if op == vc.CUSTOM:
        return ("Custom op: type its name (without `_`) and module, or leave them blank to infer "
                "them from the code (the `_name` def containing the guard, and the test file "
                "with `test_<op>` ids).")
    t = vc.TASKS_BY_OP[op]
    n = len(vc.tests_for(op, t["module"]))
    ref = "yes (merged upstream)" if t.get("reference_completion_code") else "no (not merged at the pin)"
    return (f"`keras/src/ops/{t['module']}.py` · split `{t.get('split')}` · "
            f"**{n}** Keras test ids · merged reference: {ref}")


def on_op_change(op):
    prompt = "" if op == vc.CUSTOM else vc.TASKS_BY_OP[op]["prompt"]
    return gr.Row(visible=op == vc.CUSTOM), op_info(op), prompt


def load_reference(op):
    t = vc.TASKS_BY_OP.get(op)
    if not t or not t.get("reference_completion_code"):
        gr.Warning("No merged reference for this op (queue ops are not merged at the pinned commit).")
        return gr.update()
    return t["reference_completion_code"]


def run_verify(op, custom_op, custom_module, answer, backends, run_if_lint_fails,
               run_if_passthrough):
    if not backends:
        yield "Select at least one backend.", None
        return
    order = [b for b in vc.BACKENDS if b in backends]
    if op == vc.CUSTOM:
        op_arg, module = (custom_op or "").strip() or vc.CUSTOM, custom_module
    else:
        op_arg, module = op, None
    try:
        res = None
        for res in vc.verify_iter(answer, op_arg, module, order, vc.TEST_TIMEOUT,
                                  bool(run_if_lint_fails), bool(run_if_passthrough)):
            yield vc.render_report(res), res
    except Exception as e:  # noqa: BLE001
        yield (f"## Internal error\n```text\n{type(e).__name__}: {e}\n"
               f"{traceback.format_exc()[-1500:]}\n```"), None


# ------------------------------------------------------------------ examples tab
def _ex_list(op, src):
    return EXAMPLES.get(SRC_KEYS.get(src, "base"), {}).get(op, [])


def _sample_choices(op, src):
    return [(f"sample {e['sample_id']}", i) for i, e in enumerate(_ex_list(op, src))]


def show_example(op, src, idx):
    exs = _ex_list(op, src)
    if not exs:
        return "", "_No example for this op._"
    e = exs[int(idx or 0) if int(idx or 0) < len(exs) else 0]
    head = f"**{e['source']}** · task `{e['task_id']}` · sample {e['sample_id']}\n\n"
    return e["raw_output"], (head + vc.render_recorded_grade(e.get("grade"), e.get("passthrough"))
                             + vc.render_recorded_verifier(e.get("verifier")))


def on_example_select(op, src):
    ch = _sample_choices(op, src)
    raw, grade = show_example(op, src, 0)
    return gr.Dropdown(choices=ch, value=0 if ch else None, visible=len(ch) > 1), raw, grade


# ------------------------------------------------------------------ presets
def _r3_raw(op):
    exs = EXAMPLES.get("r3", {}).get(op) or []
    return exs[0]["raw_output"] if exs else ""


ARCCOSH_PRESET = "arccosh · run 3's answer → passes Keras's tests, the verifier catches log2"
PRESETS = {
    ARCCOSH_PRESET: ("arccosh", lambda: _r3_raw("arccosh")),
    "sinc · run 3's answer → PASS (every check)": ("sinc", lambda: _r3_raw("sinc")),
    "cross · run 2a's answer → passes Keras's tests, not genuine (calls the native op)": ("cross", lambda: presets.R2A_CROSS),
    "hypot · a broken fallback (forgets to square x2) → Keras's tests and the verifier both fail it": ("hypot", lambda: presets.HYPOT_BROKEN),
}


def load_preset(name):
    if name not in PRESETS:
        gr.Warning("Pick a preset first.")
        return gr.update(), gr.update(), gr.update(), gr.update()
    op, src = PRESETS[name]
    return op, src(), "", "auto"


def load_into_verifier(op, raw):
    if not raw:
        gr.Warning("Nothing to load.")
        return gr.Tabs(), gr.update(), gr.update()
    return gr.Tabs(selected="verify"), op, raw


def _counts_md(src_key):
    strict, genuine, n = vc.example_counts(EXAMPLES, src_key)
    return f"{strict}/{n} strict, {genuine}/{n} genuine"


_C_BASE, _C_R3 = _counts_md("base"), _counts_md("r3")


ABOUT_MD = f"""
## What are backend-agnostic ops?

Keras 3 runs the same model code on several backends (JAX, TensorFlow, PyTorch, NumPy,
OpenVINO, MLX, ...). Every public op in `keras.ops` traditionally needs a **native
implementation per backend**, so each new backend has to re-implement hundreds of ops.

A *backend-agnostic fallback* writes an op **once**, in terms of other ops that the
backends already provide (`backend.ops.*`). In Keras it is a private helper next to the
public op, e.g. in `keras/src/ops/numpy.py`:

```python
def _hypot(x1, x2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hypot"):
        return backend.ops.numpy.hypot(x1, x2)      # native kernel when it exists
    ...                                             # fallback: only backend.ops.* calls
```

The guard keeps native kernels where they exist; a backend that lacks the op (or a run
that sets `KERAS_USE_BACKEND_AGNOSTIC_OPS=1`) gets the fallback.

## Why it matters

New backends such as **MLX** and **OpenVINO** (and pluggable third-party backends) then
need far fewer native ops: implement a small core of primitives and the agnostic helpers
supply the rest, with the same dtype rules, gradients and JIT behavior as the native ops.

## The project

We fine-tune a small model (a LoRA adapter on Qwen3.5-4B) to write these helpers in the
house style (`<spec>` plan + one `_<op>()` helper). This Space grades a helper like our
offline evaluation:

1. **Gate 1, contract lint** (`op_gate_checks.run_gate1_lint`): defines `_<op>`, has the
   `config._use_backend_agnostic_ops()` guard, no numpy/jax/torch/tf/mlx/openvino imports,
   no public `keras.ops`, no raw `.shape` for dynamic sizes, no data-dependent-shape ops.

   **1b. Native-passthrough check** (`native_passthrough`, from `op_verifier.py`): the
   fallback path must not call the native op it replaces (`backend.ops.numpy.<op>`
   outside the guard). Such a helper passes Keras's tests on every backend that has the
   native op but implements nothing for a backend without it, so it is **not a genuine
   fallback**. The tests still run (untick the option to skip them), but the verdict is
   at best *passes tests, not genuine*, never PASS.
2. **Splice** (`keras_test_grader.splice`): the helper replaces/creates `_<op>` in
   `keras/src/ops/<module>.py` of Keras at commit `{vc.KERAS_COMMIT[:9]}`, and the public
   op and its `Operation` class are routed through it. Each run uses a fresh copy of the
   pristine file, restored afterwards.
3. **Keras's own tests** (`keras_test_grader.run_pytest`): every `test_<op>*` id of the
   module's test file (correctness, dtype, symbolic shape, gradient tests), run with
   `force_agnostic_plugin`, which pins the agnostic flag on, so even tests that reset it
   exercise the fallback. Each backend run is limited to {vc.TEST_TIMEOUT} s.
4. **Check 3, the test-blind verifier** (`op_verifier.py` + `verifier_specs.py`, frozen before any
   verified@8 sample): for the 53 eval ops, it compares the helper with each backend's native op on
   its own inputs: values (Gate 2) and dtypes (Gate 4), plus gradients (Gate 3) and JIT (Gate 5) on
   jax. It never reads Keras's tests, so it catches mistakes they miss: run 3's `arccosh` uses
   log2 instead of the natural log and still passes every Keras test, because Keras's only arccosh
   value test uses inputs ≤ 1. The project runs it on 4 backends; this Space runs numpy + jax.

**PASS** = Gate 1 passes, every selected test passes on every backend, check 1b finds no native
passthrough (*genuine*), **and** check 3 accepts (for ops it has a spec for). Gate 1 + tests
alone is the *strict* count used in the project's tables. The
Space runs **numpy** and **jax** on CPU; the recorded grades in *Examples* also used MLX
and OpenVINO, plus (strict, run 3) the 3 image tests that use `tf.image` as reference.

## Results (selected model: run 3)

Run 3 (4B, data v4) was selected by the pre-registered protocol on held-out v2 only, before
any of its Keras-op results were graded (`SELECTION_RESULT_2.md`). Keras-op cells are
strict / genuine.

| Split | Base Qwen3.5-4B | **Run 3 (selected adapter)** |
|---|---:|---:|
| Held-out v2 (103, selection metric) | 8 | **91 = 88.3%** |
| Clean queue (32, headline) | 0 / 0 | **5 / 5 = 15.6%** |
| All queue (36) | 0 / 0 | 6 / 5 |
| Recent gold (17) | 1 / 1 | 4 / 3 |
| All 53 Keras ops | 1 / 1 | **10 / 8 = 18.9% / 15.1%** |

Queue = Keras ops not merged at the pinned commit; the clean queue leaves out 4 ops whose
core formula appears in the training data. Recent gold = ops merged upstream recently.

Run 3's two non-genuine passes are `gcd` and `arctanh` (both call the native op). Two more of
its passes are not right even though Keras's tests accept them: `arccosh` (log2 instead of the
natural log) and `rgb_to_grayscale` (float32 for integer images); check 3 rejects both. So 6 of
run 3's 10 strict passes pass every check here.

**System result (verified@8):** drawing 8 answers and keeping the first one check 3 accepts gives
13/53, all genuine (clean queue 8/32). The system offers an answer for 18 ops, and 13 of those pass
Keras's tests. It is never used to choose the model.

On the Keras ops, run 3 scores below two other trained runs (runs 2a and 2b: 12 strict); this is
reported, not acted on, because the selection rule uses held-out v2 only.

Recorded in the *Examples* tab (greedy, 53 ops): Base Qwen3.5-4B **{_C_BASE}**;
Run 3 (selected adapter) **{_C_R3}**.

## Links

- Model: {MODEL_REPO_URL}
- Dataset: {DATASET_REPO_URL}
- Code: {CODE_REPO_URL}

Keras is Apache-2.0 (c) the Keras team; its source is cloned at runtime from
`{vc.KERAS_REPO_URL}`.
"""


# ------------------------------------------------------------------ UI
with gr.Blocks(title="KerasOps Verifier") as demo:
    gr.Markdown("# KerasOps Verifier\nCheck a Keras 3 **backend-agnostic op fallback** "
                "(`_<op>()` helper) four ways: the contract lint, the native-passthrough check "
                "(the fallback must not just call the op it replaces), Keras's own test suite with "
                "the agnostic path forced on, and a **test-blind verifier** that compares values and "
                "dtypes with the native op.\n\n"
                "**Start here:** the `arccosh` preset is already selected. Click **Load preset**, "
                "then **Verify**. Run 3's `arccosh` uses log2 instead of the natural log, and it still "
                "passes every Keras test it is given; the verifier catches it. A run takes about a "
                "minute on this free CPU.")
    status = gr.Markdown(status_md())
    timer = gr.Timer(3)

    with gr.Tabs(selected="verify") as tabs:
        # ---------------- Tab 1
        with gr.Tab("Verify a helper", id="verify"):
            with gr.Row():
                with gr.Column(scale=3):
                    op_dd = gr.Dropdown(choices=vc.op_choices(), value=DEFAULT_OP, label="Op",
                                        info="op · module · split (eval_recent_gold = merged "
                                             "upstream; eval_queue = not merged at the pin)")
                    info = gr.Markdown(op_info(DEFAULT_OP))
                    with gr.Row(visible=False) as custom_row:
                        custom_op = gr.Textbox(label="Op name (no leading underscore)",
                                               placeholder="blank = infer from code")
                        custom_module = gr.Dropdown(choices=["auto", *vc.MODULES], value="auto",
                                                    label="Module (keras/src/ops/<module>.py)")
                    with gr.Row():
                        preset_dd = gr.Dropdown(choices=list(PRESETS), value=ARCCOSH_PRESET, label="Try a preset",
                                                scale=4)
                        preset_btn = gr.Button("Load preset", scale=1)
                    answer = gr.Code(value=PLACEHOLDER, language="python", lines=22,
                                     interactive=True,
                                     label="Helper code or full model answer (<spec> + ```python block)")
                    with gr.Row():
                        verify_btn = gr.Button("Verify", variant="primary")
                        ref_btn = gr.Button("Load merged Keras reference")
                        clear_btn = gr.Button("Clear")
                    with gr.Row():
                        backends = gr.CheckboxGroup(choices=list(vc.BACKENDS), value=list(vc.BACKENDS),
                                                    label="Backends (CPU)")
                        run_if_lint_fails = gr.Checkbox(
                            value=True, label="Run Keras tests even if Gate 1 fails",
                            info="the offline grader does; the verdict still needs Gate 1")
                        run_if_passthrough = gr.Checkbox(
                            value=True, label="Run Keras tests even if the fallback calls the native op",
                            info="check 1b; a flagged helper is at best 'passes tests, not genuine'")
                    with gr.Accordion("Task prompt given to the model", open=False):
                        prompt_box = gr.Markdown(vc.TASKS_BY_OP[DEFAULT_OP]["prompt"])
                with gr.Column(scale=4):
                    report = gr.Markdown("Results appear here. A run takes about a minute per op "
                                         "(Keras's tests and the verifier, on numpy + jax); the first run after "
                                         "the Space wakes up also waits for the Keras checkout.")
                    with gr.Accordion("Raw result (JSON)", open=False):
                        raw_json = gr.JSON()

        # ---------------- Tab 2
        with gr.Tab("Examples", id="examples"):
            gr.Markdown(f"Greedy answers for the 53 eval Keras ops, produced offline (no inference "
                        f"runs here), from two sources: **{SRC_BASE}** (untrained) and **{SRC_R3}** "
                        "(the released LoRA adapter, selected per `SELECTION_RESULT_2.md`). Each has "
                        "the grade recorded by `keras_test_grader.py` (numpy, jax, mlx, openvino; "
                        "run 3 is the strict grade, which adds the `tf.image`-referenced image tests) "
                        "and the check-1b result from the project's passthrough audit: **genuine** = "
                        "passes and the fallback does its own computation. "
                        "**Load into verifier** re-runs one live on numpy + jax.")
            with gr.Row():
                ex_op = gr.Dropdown(choices=vc.op_choices(include_custom=False), value=DEFAULT_OP,
                                    label="Op", scale=3)
                ex_src = gr.Radio(choices=[SRC_BASE, SRC_R3], value=SRC_R3, label="Source", scale=3)
                ex_sample = gr.Dropdown(choices=_sample_choices(DEFAULT_OP, SRC_R3), value=0,
                                        label="Sample", visible=False, scale=1)
            _raw0, _grade0 = show_example(DEFAULT_OP, SRC_R3, 0)
            with gr.Row():
                with gr.Column(scale=3):
                    ex_answer = gr.Code(value=_raw0, language="markdown", interactive=False,
                                        lines=24, label="Model answer")
                    load_btn = gr.Button("Load into verifier", variant="primary")
                with gr.Column(scale=2):
                    ex_grade = gr.Markdown(_grade0)
            with gr.Accordion(f"All ops: recorded grades ({SRC_BASE}: {_C_BASE}; "
                              f"{SRC_R3}: {_C_R3})", open=False):
                gr.Dataframe(value=vc.examples_table(EXAMPLES),
                             headers=["op", "module", "split", SRC_BASE, SRC_R3, f"{SRC_R3}: verifier"],
                             interactive=False, wrap=True)

        # ---------------- Tab 3
        with gr.Tab("About", id="about"):
            gr.Markdown(ABOUT_MD)

    # ---------------- events
    demo.load(status_tick, outputs=[status, timer])
    timer.tick(status_tick, outputs=[status, timer])
    op_dd.change(on_op_change, inputs=op_dd, outputs=[custom_row, info, prompt_box])
    ref_btn.click(load_reference, inputs=op_dd, outputs=answer)
    preset_btn.click(load_preset, inputs=preset_dd, outputs=[op_dd, answer, custom_op, custom_module])
    clear_btn.click(lambda: ("", "", None), outputs=[answer, report, raw_json])
    verify_btn.click(run_verify,
                     inputs=[op_dd, custom_op, custom_module, answer, backends, run_if_lint_fails,
                             run_if_passthrough],
                     outputs=[report, raw_json], concurrency_limit=1, concurrency_id="verify"
                     ).then(status_md, outputs=status)
    ex_op.change(on_example_select, inputs=[ex_op, ex_src], outputs=[ex_sample, ex_answer, ex_grade])
    ex_src.change(on_example_select, inputs=[ex_op, ex_src], outputs=[ex_sample, ex_answer, ex_grade])
    ex_sample.change(show_example, inputs=[ex_op, ex_src, ex_sample], outputs=[ex_answer, ex_grade])
    load_btn.click(load_into_verifier, inputs=[ex_op, ex_answer], outputs=[tabs, op_dd, answer])

demo.queue(max_size=32)

if __name__ == "__main__":
    demo.launch()

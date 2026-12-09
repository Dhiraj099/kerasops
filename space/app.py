"""KerasOps Verifier: Gradio UI for a CPU-only Hugging Face Space.

All verification logic lives in verify_core.py (importable without gradio); this
file only builds the interface. No model inference runs in the Space.
"""
import os
import traceback

import gradio as gr

import verify_core as vc

vc.ensure_keras_background()  # clone Keras @ pinned commit while the UI starts

EXAMPLES = vc.load_examples()
BASE_MODEL = next((e["model"] for L in EXAMPLES["base"].values() for e in L), "base model")
R1_MODEL = next((e["model"] for L in EXAMPLES["r1"].values() for e in L), None)
SRC_BASE = f"Base model ({BASE_MODEL}, untrained)"
SRC_R1 = f"Trained model ({R1_MODEL})" if R1_MODEL else "Trained model (R1): not uploaded yet"
DEFAULT_OP = "hypot" if "hypot" in vc.TASKS_BY_OP else vc.TASKS[0]["op"]

MODEL_REPO_URL = os.environ.get("KOPS_MODEL_URL", "https://huggingface.co/<user>/<model-repo>")  # set as a Space variable
DATASET_REPO_URL = os.environ.get("KOPS_DATASET_URL", "https://huggingface.co/datasets/<user>/<dataset-repo>")  # set as a Space variable
CODE_REPO_URL = os.environ.get("KOPS_CODE_URL", "https://github.com/<user>/<code-repo>")  # set as a Space variable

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


def run_verify(op, custom_op, custom_module, answer, backends, run_if_lint_fails):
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
                                  bool(run_if_lint_fails)):
            yield vc.render_report(res), res
    except Exception as e:  # noqa: BLE001
        yield (f"## Internal error\n```text\n{type(e).__name__}: {e}\n"
               f"{traceback.format_exc()[-1500:]}\n```"), None


# ------------------------------------------------------------------ examples tab
def _ex_list(op, src):
    return EXAMPLES["r1" if src == SRC_R1 else "base"].get(op, [])


def _sample_choices(op, src):
    return [(f"sample {e['sample_id']}", i) for i, e in enumerate(_ex_list(op, src))]


def show_example(op, src, idx):
    exs = _ex_list(op, src)
    if not exs:
        msg = ("_No trained-model answers yet. Add `data/examples_r1.jsonl` to the Space "
               "(see README) and restart it._" if src == SRC_R1 else "_No example for this op._")
        return "", msg
    e = exs[int(idx or 0) if int(idx or 0) < len(exs) else 0]
    head = f"**{e['model']}** · task `{e['task_id']}` · sample {e['sample_id']}\n\n"
    return e["raw_output"], head + vc.render_recorded_grade(e.get("grade"))


def on_example_select(op, src):
    ch = _sample_choices(op, src)
    raw, grade = show_example(op, src, 0)
    return gr.Dropdown(choices=ch, value=0 if ch else None, visible=len(ch) > 1), raw, grade


def load_into_verifier(op, raw):
    if not raw:
        gr.Warning("Nothing to load.")
        return gr.Tabs(), gr.update(), gr.update()
    return gr.Tabs(selected="verify"), op, raw


def _pass_count(src_key):
    exs = [L[0] for L in EXAMPLES[src_key].values() if L]
    return sum(bool((e.get("grade") or {}).get("passed")) for e in exs), len(exs)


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

We fine-tune a small model to write these helpers in the house style (`<spec>` plan +
one `_<op>()` helper). This Space grades a helper exactly like our offline evaluation:

1. **Gate 1, contract lint** (`op_gate_checks.run_gate1_lint`): defines `_<op>`, has the
   `config._use_backend_agnostic_ops()` guard, no numpy/jax/torch/tf/mlx/openvino imports,
   no public `keras.ops`, no raw `.shape` for dynamic sizes, no data-dependent-shape ops.
2. **Splice** (`keras_test_grader.splice`): the helper replaces/creates `_<op>` in
   `keras/src/ops/<module>.py` of Keras at commit `{vc.KERAS_COMMIT[:9]}`, and the public
   op and its `Operation` class are routed through it. Each run uses a fresh copy of the
   pristine file, restored afterwards.
3. **Keras's own tests** (`keras_test_grader.run_pytest`): every `test_<op>*` id of the
   module's test file (correctness, dtype, symbolic shape, gradient tests), run with
   `force_agnostic_plugin`, which pins the agnostic flag on, so even tests that reset it
   exercise the fallback. Each backend run is limited to {vc.TEST_TIMEOUT} s.

**PASS** = Gate 1 passes **and** every selected test passes on every backend. The Space
runs **numpy** and **jax** on CPU; the recorded grades in *Examples* also used MLX and
OpenVINO.

Recorded base-model result ({BASE_MODEL}, greedy): **{_pass_count('base')[0]}/{_pass_count('base')[1]}**
ops pass.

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
                "(`_<op>()` helper) against the contract lint and Keras's own test suite, "
                "with the agnostic path forced on.")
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
                    with gr.Accordion("Task prompt given to the model", open=False):
                        prompt_box = gr.Markdown(vc.TASKS_BY_OP[DEFAULT_OP]["prompt"])
                with gr.Column(scale=4):
                    report = gr.Markdown("Results appear here. A run takes ~10-40 s per op "
                                         "(numpy + jax).")
                    with gr.Accordion("Raw result (JSON)", open=False):
                        raw_json = gr.JSON()

        # ---------------- Tab 2
        with gr.Tab("Examples", id="examples"):
            gr.Markdown("Answers produced offline (no inference runs here) with the grade recorded "
                        "by `keras_test_grader.py` (numpy, jax, mlx, openvino). "
                        "**Load into verifier** re-runs one live on numpy + jax.")
            with gr.Row():
                ex_op = gr.Dropdown(choices=vc.op_choices(include_custom=False), value=DEFAULT_OP,
                                    label="Op", scale=3)
                ex_src = gr.Radio(choices=[SRC_BASE, SRC_R1], value=SRC_BASE, label="Source", scale=3)
                ex_sample = gr.Dropdown(choices=_sample_choices(DEFAULT_OP, SRC_BASE), value=0,
                                        label="Sample", visible=False, scale=1)
            _raw0, _grade0 = show_example(DEFAULT_OP, SRC_BASE, 0)
            with gr.Row():
                with gr.Column(scale=3):
                    ex_answer = gr.Code(value=_raw0, language="markdown", interactive=False,
                                        lines=24, label="Model answer")
                    load_btn = gr.Button("Load into verifier", variant="primary")
                with gr.Column(scale=2):
                    ex_grade = gr.Markdown(_grade0)
            with gr.Accordion("All ops: recorded grades", open=False):
                gr.Dataframe(value=vc.examples_table(EXAMPLES),
                             headers=["op", "module", "split", "base model", "trained (R1)"],
                             interactive=False, wrap=True)

        # ---------------- Tab 3
        with gr.Tab("About", id="about"):
            gr.Markdown(ABOUT_MD)

    # ---------------- events
    demo.load(status_tick, outputs=[status, timer])
    timer.tick(status_tick, outputs=[status, timer])
    op_dd.change(on_op_change, inputs=op_dd, outputs=[custom_row, info, prompt_box])
    ref_btn.click(load_reference, inputs=op_dd, outputs=answer)
    clear_btn.click(lambda: ("", "", None), outputs=[answer, report, raw_json])
    verify_btn.click(run_verify,
                     inputs=[op_dd, custom_op, custom_module, answer, backends, run_if_lint_fails],
                     outputs=[report, raw_json], concurrency_limit=1, concurrency_id="verify"
                     ).then(status_md, outputs=status)
    ex_op.change(on_example_select, inputs=[ex_op, ex_src], outputs=[ex_sample, ex_answer, ex_grade])
    ex_src.change(on_example_select, inputs=[ex_op, ex_src], outputs=[ex_sample, ex_answer, ex_grade])
    ex_sample.change(show_example, inputs=[ex_op, ex_src, ex_sample], outputs=[ex_answer, ex_grade])
    load_btn.click(load_into_verifier, inputs=[ex_op, ex_answer], outputs=[tabs, op_dd, answer])

demo.queue(max_size=32)

if __name__ == "__main__":
    demo.launch()

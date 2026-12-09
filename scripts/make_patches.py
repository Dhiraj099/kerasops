"""Turn verified backend-agnostic `_<op>()` helpers into reviewable Keras patches.

For each task whose completion PASSED the grader (queue ops only by default):

  1. Reset a dedicated Keras worktree to the pinned commit.
  2. Insert the helper idiomatically into keras/src/ops/<module>.py:
       * new helper  -> right after the public `def <op>(...)`, or, when the
         Operation class binds `call_fn = backend.ops.<module>.<op>` at class
         creation (ElementwiseUnary/BinaryOperation), right before that class
         with `call_fn = _<op>` (the merged `_exp2` / `_squareplus` layout);
       * existing helper (a fix) -> replaced in place;
       * the public function and its Operation class are routed through
         `_<op>`; missing imports go into the module's import block.
  3. Parameterize the op's eager tests in keras/src/ops/<module>_test.py with
     `named_product(BACKEND_AGNOSTIC_OPS)` + flag set + `self.addCleanup`, the
     way the merged `i0` PR (5c5480d8) does. Symbolic shape tests and tests
     with unsupported parameterization are left unchanged and noted.
  4. ruff (isort fix + format + check, repo pyproject.toml).
  5. Run `pytest keras/src/ops/<module>_test.py -k test_<op>` per backend,
     once with the default flag and once with the flag forced on
     (force_agnostic_plugin). Optional baseline on the pristine tree and
     optional repro scripts (pristine vs patched).
  6. Write <out>/<op>.patch (git diff), <out>/<op>.json and <out>/INDEX.md.

Usage:
  python make_patches.py --tasks T.jsonl --completions C.jsonl --results R.jsonl \
      [--repo /tmp/agentA/keras] [--commit 5c5480d8] [--worktree ../patch_wt] \
      [--out ../patches] [--splits eval_queue] [--ops sinc,rsqrt] \
      [--backends numpy,jax,mlx,openvino] [--baseline fix|all|none] \
      [--repro squareplus=repro_squareplus.py] [--ruff PATH]
"""

import argparse
import ast
import builtins
import collections
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from keras_test_grader import SCOPE_IMPORTS  # noqa: E402
from keras_test_grader import _module_level_names  # noqa: E402
from op_gate_checks import extract_code_and_spec  # noqa: E402
from op_gate_checks import run_gate1_lint  # noqa: E402

PY = os.environ.get("KOPS_PYTHON", "/tmp/agentA/venv/bin/python")
KOPS = SCRIPTS.parent

BACKEND_AGNOSTIC_OPS_SRC = """BACKEND_AGNOSTIC_OPS = [
    {"testcase_name": "backend_specific", "backend_agnostic_ops": False},
    {"testcase_name": "backend_agnostic", "backend_agnostic_ops": True},
]
"""
TEST_IMPORTS = {
    "parameterized": "from absl.testing import parameterized",
    "config": "from keras.src.backend import config",
    "named_product": "from keras.src.testing.test_utils import named_product",
}
FLAG_LINES = (
    "config._set_use_backend_agnostic_ops(backend_agnostic_ops)",
    "self.addCleanup(config._set_use_backend_agnostic_ops, False)",
)


class PatchError(Exception):
    pass


# ------------------------------------------------------------------ helpers
def sh(cmd, cwd=None, env=None, timeout=None, check=False):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=timeout)
    if check and p.returncode:
        raise PatchError(f"{' '.join(map(str, cmd))} failed: {p.stderr[-800:]}")
    return p


def split_lines(src):
    # bytes.splitlines only splits on \n / \r / \r\n, like the tokenizer.
    return [b.decode() for b in src.encode().splitlines(keepends=True)]


def node_start(n):
    return min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])])


def top_level_defs(tree):
    """name -> (start, end, node), 1-based inclusive, decorators included."""
    out = {}
    for n in tree.body:
        names = []
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [n.name]
        elif isinstance(n, ast.Assign):
            names = [t.id for t in n.targets if isinstance(t, ast.Name)]
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names = [n.target.id]
        for nm in names:
            out[nm] = (node_start(n), n.end_lineno, n)
    return out


def last_import_line(tree):
    last = 0
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            last = n.end_lineno
        elif last and not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)):
            break
    return last


def free_names(tree):
    bound, used = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            (used if isinstance(n.ctx, ast.Load) else bound).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            bound |= {a.asname or a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
    return used - bound


def import_lines(node):
    """force-single-line spelling of an import node."""
    if isinstance(node, ast.Import):
        return [ast.unparse(ast.Import(names=[a])) for a in node.names]
    return [ast.unparse(ast.ImportFrom(module=node.module, names=[a], level=node.level))
            for a in node.names]


def add_imports(src, lines_to_add):
    """Append import lines to the module's top-level import block (isort runs later)."""
    if not lines_to_add:
        return src
    tree = ast.parse(src)
    at = last_import_line(tree)
    if not at:
        raise PatchError("module has no import block")
    lines = split_lines(src)
    lines[at:at] = [l + "\n" for l in lines_to_add]
    return "".join(lines)


# ------------------------------------------------------------------ candidate
def prepare_candidate(code, module_defs, helper, remove_names):
    """Return (block_text, import_nodes, defined_names, notes).

    Drops top-level imports (re-added to the module's import block), bare
    top-level expressions (examples/prints), and definitions identical to ones
    already in the module. A different redefinition of an existing name that is
    neither the helper nor in remove_names is a conflict."""
    tree = ast.parse(code)
    lines = split_lines(code)
    drop = set()
    imports, names, notes = [], [], []
    for n in tree.body:
        span = range(node_start(n) - 1, n.end_lineno)
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            imports.append(n)
            drop.update(span)
        elif isinstance(n, ast.Expr):
            drop.update(span)
            notes.append(f"dropped top-level expression at candidate line {n.lineno}")
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)):
            nms = list(top_level_defs(ast.Module(body=[n], type_ignores=[])))
            for nm in nms:
                if nm in module_defs and nm != helper and nm not in remove_names:
                    if ast.dump(module_defs[nm][2]) == ast.dump(n):
                        drop.update(span)
                        notes.append(f"dropped `{nm}`: identical definition already in module")
                    else:
                        raise PatchError(f"candidate redefines existing module name `{nm}` differently")
                else:
                    names.append(nm)
        else:
            notes.append(f"kept unexpected top-level {type(n).__name__} at candidate line {n.lineno}")
    kept = [l for i, l in enumerate(lines) if i not in drop]
    block = re.sub(r"\n{3,}", "\n\n\n", "".join(kept)).strip("\n") + "\n"
    return block, imports, names, notes


# ------------------------------------------------------------------ module edit
def native_ref_re(module, op):
    return rf"backend\.(?:ops\.)?{re.escape(module)}\.{re.escape(op)}\b"


def find_op_classes(tree, defs, op, module):
    """Operation classes of `op`: referenced via `Cls(...).symbolic_call` in the
    public function, or containing a native `backend.ops.<module>.<op>` ref."""
    names = []
    pub = defs.get(op)
    if pub:
        for n in ast.walk(pub[2]):
            if (isinstance(n, ast.Attribute) and n.attr == "symbolic_call"
                    and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)):
                names.append(n.value.func.id)
    rx = re.compile(native_ref_re(module, op))
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and n.name not in names and rx.search(ast.unparse(n)):
            names.append(n.name)
    return [c for c in dict.fromkeys(names) if c in defs and isinstance(defs[c][2], ast.ClassDef)]


def binds_call_fn(cls_node, module, op):
    rx = re.compile(native_ref_re(module, op) + r"$")
    for st in cls_node.body:
        if (isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "call_fn" for t in st.targets)
                and rx.match(ast.unparse(st.value))):
            return True
    return False


def insert_helper(src, op, module, code, remove_names=()):
    helper = f"_{op}"
    tree = ast.parse(src)
    defs = top_level_defs(tree)
    block, cand_imports, cand_names, notes = prepare_candidate(code, defs, helper, set(remove_names))
    if helper not in cand_names:
        raise PatchError(f"candidate does not define `{helper}`")
    if op not in defs or not isinstance(defs[op][2], ast.FunctionDef):
        raise PatchError(f"public function `{op}` not found in keras/src/ops/{module}.py")
    info = {"kind": "replace_helper" if helper in defs else "new_helper", "notes": notes}
    classes = find_op_classes(tree, defs, op, module)
    info["op_classes"] = classes
    lines = split_lines(src)

    # 1) reroute the public function and its Operation class(es) (no line shifts)
    call_rx = re.compile(native_ref_re(module, op) + r"\s*\(")
    bind_rx = re.compile(r"(\bcall_fn\s*=\s*)" + native_ref_re(module, op) + r"(?!\s*\()")
    rerouted = collections.Counter()
    for name in [op] + classes:
        s, e, _ = defs[name]
        for i in range(s - 1, e):
            new, k1 = call_rx.subn(f"{helper}(", lines[i])
            new, k2 = bind_rx.subn(rf"\g<1>{helper}", new)
            if k1 or k2:
                rerouted[name] += k1 + k2
                lines[i] = new
    info["rerouted"] = dict(rerouted)

    # 2) place the helper block
    splices = []  # (start_idx, end_idx_exclusive, new_lines)
    if info["kind"] == "replace_helper":
        s, e, _ = defs[helper]
        splices.append((s - 1, e, [block]))
        info["placement"] = f"replaces existing `{helper}` in place (line {s})"
        for nm in sorted(set(remove_names) - {helper}):
            if nm in defs and nm not in cand_names:
                rs, re_, _ = defs[nm]
                splices.append((rs - 1, re_, []))
                notes.append(f"removed `{nm}` (task remove_names)")
        for nm in cand_names:
            if nm != helper and nm in defs:
                rs, re_, _ = defs[nm]
                splices.append((rs - 1, re_, []))  # re-emitted inside the block
    else:
        for nm in remove_names:
            if nm in defs:
                rs, re_, _ = defs[nm]
                splices.append((rs - 1, re_, []))
                notes.append(f"removed `{nm}` (task remove_names)")
        bound = [c for c in classes if binds_call_fn(defs[c][2], module, op)]
        if bound:
            at = min(defs[c][0] for c in bound) - 1
            info["placement"] = (f"before class {bound[0]} (its `call_fn` binds at class creation; "
                                 "same layout as merged `_exp2`/`_squareplus`)")
        else:
            at = defs[op][1]
            info["placement"] = f"after public function `{op}`"
        splices.append((at, at, ["\n\n" + block + "\n\n"]))
    for s, e, new in sorted(splices, key=lambda t: t[0], reverse=True):
        lines[s:e] = new
    out = "".join(lines)
    out = re.sub(r"\n{4,}", "\n\n\n", out)

    # 3) imports: names the prompt promises (SCOPE_IMPORTS) + the candidate's own
    present = _module_level_names(out)
    used = free_names(ast.parse(block))
    adds = [SCOPE_IMPORTS[n] for n in SCOPE_IMPORTS if n in used and n not in present]
    for node in cand_imports:
        for line in import_lines(node):
            alias = ast.parse(line).body[0].names[0]
            nm = alias.asname or alias.name.split(".")[0]
            if nm not in present and line not in adds:
                adds.append(line)
    out = add_imports(out, adds)
    info["imports_added"] = adds
    present = _module_level_names(out)
    undefined = sorted(used - present - set(dir(builtins)))
    if undefined:
        notes.append(f"names used by the helper but not defined in the module: {undefined}")
    info["undefined_names"] = undefined

    # 4) leftovers the reviewer should know about
    hs = top_level_defs(ast.parse(out))[helper]
    others = []
    for i, l in enumerate(split_lines(out), 1):
        if re.search(native_ref_re(module, op), l) and not (hs[0] <= i <= hs[1]):
            others.append(f"{i}: {l.strip()}")
    info["other_native_references"] = others
    ast.parse(out)
    return out, info


# ------------------------------------------------------------------ test edit
def _is_param_deco(d):
    f = d.func if isinstance(d, ast.Call) else d
    txt = ast.unparse(f)
    return txt.startswith("parameterized.") or "parametrize" in txt


def _refs_any(node, names):
    for n in ast.walk(node):
        if isinstance(n, ast.Attribute) and n.attr in names:
            return True
        if isinstance(n, ast.Name) and n.id in names:
            return True
    return False


def _byte_insert(lines, lineno, col, text):
    b = lines[lineno - 1].encode()
    lines[lineno - 1] = (b[:col] + text.encode() + b[col:]).decode()


def parameterize_tests(src, op, op_names):
    tree = ast.parse(src)
    lines = split_lines(src)
    defs = top_level_defs(tree)
    pat = re.compile(rf"^test_{re.escape(op)}(_|$)")
    info = {"parameterized": [], "unchanged": [], "constant_added": False, "imports_added": []}
    const_line = defs["BACKEND_AGNOSTIC_OPS"][0] if "BACKEND_AGNOSTIC_OPS" in defs else None
    inline, inserts = [], []  # (line, col, text) / (before_line, [lines])
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        for fn in cls.body:
            if not (isinstance(fn, ast.FunctionDef) and pat.match(fn.name)):
                continue
            tid = f"{cls.name}::{fn.name}"
            body_txt = ast.unparse(fn)
            if "Shape" in cls.name:
                info["unchanged"].append({"test": tid, "reason": "symbolic shape test (flag has no effect)"})
                continue
            if not _refs_any(fn, op_names):
                info["unchanged"].append({"test": tid, "reason": f"does not call {sorted(op_names)}"})
                continue
            if ("backend_agnostic_ops" in [a.arg for a in fn.args.args]
                    or "_set_use_backend_agnostic_ops" in body_txt
                    or any("BACKEND_AGNOSTIC_OPS" in ast.unparse(d) for d in fn.decorator_list)):
                info["unchanged"].append({"test": tid, "reason": "already covers both paths"})
                continue
            if const_line and node_start(fn) < const_line:
                info["unchanged"].append({"test": tid, "reason": "defined above BACKEND_AGNOSTIC_OPS"})
                continue
            if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.posonlyargs:
                info["unchanged"].append({"test": tid, "reason": "unusual signature"})
                continue
            pdecos = [d for d in fn.decorator_list if _is_param_deco(d)]
            if not pdecos:
                mode = "decorator_added"
            elif (len(pdecos) == 1 and isinstance(pdecos[0], ast.Call)
                  and ast.unparse(pdecos[0].func) == "parameterized.named_parameters"
                  and len(pdecos[0].args) == 1 and not pdecos[0].keywords
                  and isinstance(pdecos[0].args[0], ast.Call)
                  and ast.unparse(pdecos[0].args[0].func) == "named_product"):
                mode = "named_product_extended"
            else:
                info["unchanged"].append({"test": tid, "reason": "unsupported parameterization: "
                                          + ast.unparse(pdecos[0])[:80]})
                continue
            # body: after docstring and leading local imports, above leading comments
            stmts = list(fn.body)
            if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) \
                    and isinstance(stmts[0].value.value, str):
                stmts = stmts[1:]
            while stmts and isinstance(stmts[0], (ast.Import, ast.ImportFrom)):
                stmts = stmts[1:]
            if not stmts:
                info["unchanged"].append({"test": tid, "reason": "empty body"})
                continue
            first = stmts[0]
            at = node_start(first)
            while at - 2 >= 0 and lines[at - 2].strip().startswith("#"):
                at -= 1
            ind = " " * first.col_offset
            my_inserts = [(at, [ind + l + "\n" for l in FLAG_LINES])]
            # signature: `backend_agnostic_ops` first after `self` (merged style)
            args = fn.args.args
            if len(args) >= 2:
                my_inline = [(args[1].lineno, args[1].col_offset, "backend_agnostic_ops, ")]
            else:
                my_inline = [(args[0].end_lineno, args[0].end_col_offset, ", backend_agnostic_ops")]
            # decorator
            if mode == "decorator_added":
                my_inserts.append((fn.lineno, [" " * fn.col_offset
                                               + "@parameterized.named_parameters(named_product(BACKEND_AGNOSTIC_OPS))\n"]))
            else:
                npc = pdecos[0].args[0]
                txt = "BACKEND_AGNOSTIC_OPS, " if (npc.args or npc.keywords) else "BACKEND_AGNOSTIC_OPS"
                ln, col = npc.func.end_lineno, npc.func.end_col_offset
                if lines[ln - 1].encode()[col:col + 1] != b"(":
                    info["unchanged"].append({"test": tid, "reason": "could not locate `named_product(`"})
                    continue
                my_inline.append((ln, col + 1, txt))
            inserts += my_inserts
            inline += my_inline
            info["parameterized"].append({"test": tid, "how": mode})
    if not info["parameterized"]:
        return src, info
    for ln, col, txt in sorted(inline, key=lambda t: (t[0], t[1]), reverse=True):
        _byte_insert(lines, ln, col, txt)
    for at, new in sorted(inserts, key=lambda t: t[0], reverse=True):
        lines[at - 1:at - 1] = new
    out = "".join(lines)
    present = _module_level_names(out)
    adds = [line for nm, line in TEST_IMPORTS.items() if nm not in present]
    out = add_imports(out, adds)
    info["imports_added"] = adds
    if "BACKEND_AGNOSTIC_OPS" not in present:
        at = last_import_line(ast.parse(out))
        ls = split_lines(out)
        ls[at:at] = ["\n\n" + BACKEND_AGNOSTIC_OPS_SRC]
        out = "".join(ls)
        info["constant_added"] = True
    ast.parse(out)
    return out, info


# ------------------------------------------------------------------ ruff
def ruff_clean(ruff, wt, rel):
    c = sh([ruff, "check", "--config", "pyproject.toml", rel], cwd=wt)
    f = sh([ruff, "format", "--check", "--config", "pyproject.toml", rel], cwd=wt)
    return {"check_ok": c.returncode == 0, "format_ok": f.returncode == 0,
            "output": (c.stdout + f.stdout)[-1200:] if (c.returncode or f.returncode) else ""}


def ruff_fix(ruff, wt, rel):
    sh([ruff, "check", "--config", "pyproject.toml", "--select", "I", "--fix", rel], cwd=wt)
    sh([ruff, "format", "--config", "pyproject.toml", rel], cwd=wt)


# ------------------------------------------------------------------ tests
def torch_available():
    return sh([PY, "-c", "import torch"]).returncode == 0


def run_tests(wt, module, op, backend, forced, plugins, timeout):
    with tempfile.TemporaryDirectory() as td:
        junit = Path(td) / "j.xml"
        env = dict(os.environ, KERAS_BACKEND=backend, JAX_PLATFORMS="cpu",
                   PYTHONPATH=f"{wt}:{SCRIPTS}")
        env.pop("KERAS_USE_BACKEND_AGNOSTIC_OPS", None)
        cmd = [PY, "-m", "pytest", f"keras/src/ops/{module}_test.py", "-k", f"test_{op}",
               "-o", "addopts=", "-p", "no:cacheprovider", "-q", f"--junitxml={junit}"]
        for p in plugins:
            cmd += ["-p", p]
        if forced:
            env["KERAS_USE_BACKEND_AGNOSTIC_OPS"] = "1"
            cmd += ["-p", "force_agnostic_plugin"]
        try:
            proc = subprocess.run(cmd, cwd=wt, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"run_error": f"timeout after {timeout}s", "passed": 0, "failed": 0, "skipped": 0, "total": 0}
        res = {"passed": 0, "failed": 0, "skipped": 0, "total": 0, "run_error": None,
               "by_variant": {}, "failures": [], "k_matches_excluded": 0}
        if not junit.exists():
            res["run_error"] = (proc.stdout + proc.stderr)[-1500:]
            return res
        pat = re.compile(rf"^test_{re.escape(op)}(_|$)")
        variants = collections.defaultdict(collections.Counter)
        for tc in ET.parse(junit).iter("testcase"):
            name, cls = tc.get("name", ""), tc.get("classname", "")
            status, msg = "passed", ""
            for tag in ("failure", "error", "skipped"):
                el = tc.find(tag)
                if el is not None:
                    status = {"failure": "failed", "error": "failed", "skipped": "skipped"}[tag]
                    msg = (el.get("message") or el.text or "")[:300]
                    break
            if not name.startswith("test"):
                res["run_error"] = f"collection error in {cls or name}: {msg}"
                continue
            if not pat.match(name):
                res["k_matches_excluded"] += 1
                continue
            res["total"] += 1
            res[status] += 1
            v = ("backend_agnostic" if "backend_agnostic" in name else
                 "backend_specific" if "backend_specific" in name else "unparameterized")
            variants[v][status] += 1
            if status == "failed" and len(res["failures"]) < 8:
                res["failures"].append([f"{cls.rsplit('.', 1)[-1]}::{name}", msg])
        res["by_variant"] = {k: dict(v) for k, v in variants.items()}
        if res["total"] == 0 and proc.returncode not in (0, 5) and not res["run_error"]:
            res["run_error"] = (proc.stdout + proc.stderr)[-1500:]
        return res


def run_suite(wt, module, op, backends, plugins, timeout):
    out = {}
    for mode, forced in (("default_flag", False), ("forced_agnostic", True)):
        out[mode] = {}
        for b in backends:
            r = run_tests(wt, module, op, b, forced, plugins, timeout)
            out[mode][b] = r
            print(f"    {mode:16s} {b:9s} {r['passed']}/{r['total']} passed"
                  + (f", {r['failed']} failed" if r["failed"] else "")
                  + (f", {r['skipped']} skipped" if r["skipped"] else "")
                  + (" RUN_ERROR" if r["run_error"] else ""), flush=True)
    return out


def run_repro(wt, script, backends, timeout):
    out = {}
    for b in backends:
        env = dict(os.environ, KERAS_BACKEND=b, JAX_PLATFORMS="cpu", PYTHONPATH=f"{wt}")
        env.pop("KERAS_USE_BACKEND_AGNOSTIC_OPS", None)
        with tempfile.TemporaryDirectory() as td:
            p = subprocess.run([PY, str(script)], cwd=td, env=env, capture_output=True,
                               text=True, timeout=timeout)
        tail = [l for l in (p.stdout + p.stderr).strip().splitlines() if l.strip()][-3:]
        out[b] = {"exit_code": p.returncode, "tail": tail}
    return out


def exclusion_hits(module, parameterized, lists):
    """Entries in backend exclusion lists that name a test we rename."""
    hits = []
    for path in lists:
        try:
            entries = [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]
        except OSError:
            continue
        for t in parameterized:
            prefix = f"keras/src/ops/{module}_test.py::{t['test']}"
            hits += [f"{path}: {e}" for e in entries if e == prefix or e.startswith(prefix + "_")]
    return hits


def update_tf_free_list(wt, module, parameterized):
    """Keras's TF-free CI skips tests by exact node id. A test we parameterize with a decorator gets
    `_backend_agnostic` / `_backend_specific` suffixes, so its entry is replaced by the two new ids."""
    path = Path(wt, ".github/workflows/config/tf_free_ignored_tests.txt")
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    changed, out = [], []
    for line in lines:
        e = line.strip()
        hit = next((t for t in parameterized if t.get("how") == "decorator_added"
                    and e == f"keras/src/ops/{module}_test.py::{t['test']}"), None)
        if hit:
            out += [f"{e}_backend_agnostic\n", f"{e}_backend_specific\n"]
            changed.append(e)
        else:
            out.append(line)
    if changed:
        path.write_text("".join(out))
    return changed


# ------------------------------------------------------------------ git
def reset_worktree(wt, commit):
    sh(["git", "-C", wt, "reset", "-q", "--hard", commit], check=True)
    sh(["git", "-C", wt, "clean", "-qfdx"], check=True)


def ensure_worktree(repo, wt, commit):
    if not Path(wt, ".git").exists():
        sh(["git", "-C", repo, "worktree", "add", "--detach", wt, commit], check=True)
    head = sh(["git", "-C", wt, "rev-parse", "HEAD"], check=True).stdout.strip()
    if wt == str(Path(repo).resolve()):
        raise PatchError("refusing to use the main repo checkout as the worktree")
    return head


# ------------------------------------------------------------------ per op
def verdict_of(rec):
    reasons = []
    for f, lint in rec["lint"]["patched"].items():
        if not (lint["check_ok"] and lint["format_ok"]):
            reasons.append(f"ruff not clean on {f}")
    for mode, per in rec["results"]["patched"].items():
        for b, r in per.items():
            if r["run_error"]:
                reasons.append(f"{mode}/{b}: run error")
            elif r["failed"]:
                reasons.append(f"{mode}/{b}: {r['failed']} failed")
            elif r["passed"] == 0:
                reasons.append(f"{mode}/{b}: no tests passed")
            elif (mode == "default_flag" and rec["tests"]["parameterized"]
                  and r["by_variant"].get("backend_agnostic", {}).get("passed", 0) == 0):
                reasons.append(f"{mode}/{b}: no backend_agnostic variant ran")
    if not rec.get("applies_cleanly", False):
        reasons.append("patch does not apply cleanly")
    for b, r in (rec.get("repro", {}).get("patched") or {}).items():
        if r["exit_code"]:
            reasons.append(f"repro fails on {b}")
    return ("verified" if not reasons else "failed"), reasons


def process(task, comp, grade, a, head):
    op, module = task["op"], task["module"]
    wt = a.worktree
    mod_rel, test_rel = f"keras/src/ops/{module}.py", f"keras/src/ops/{module}_test.py"
    rec = {"op": op, "module": module, "task_id": task["task_id"], "split": task.get("split"),
           "sample_id": comp.get("sample_id", 0), "commit": head,
           "grader": {k: grade.get(k) for k in ("passed", "category", "graded_by") if k in grade},
           "notes": []}
    plugins = []
    if module == "nn" and not a._torch:
        plugins.append("torchless_nn_test_plugin")
        rec["notes"].append("torch not installed: nn_test.py collected with torchless_nn_test_plugin "
                            "(stubs 3 torch-only imports; TorchNNDistributedTest not run)")
    rec["pytest_plugins"] = plugins
    code, _spec = extract_code_and_spec(comp["raw_output"])
    g1 = run_gate1_lint(code, op)
    rec["gate1"] = {"passed": g1.passed, "category": g1.category, "details": g1.details[:3]}

    reset_worktree(wt, a.commit)
    rec["lint"] = {"ruff": sh([a.ruff, "--version"]).stdout.strip(),
                   "pristine": {f: ruff_clean(a.ruff, wt, f) for f in (mod_rel, test_rel)}}
    rec["results"] = {}
    rec["repro"] = {}
    mod_src = Path(wt, mod_rel).read_text()
    kind = "replace_helper" if f"_{op}" in top_level_defs(ast.parse(mod_src)) else "new_helper"
    if a.baseline == "all" or (a.baseline == "fix" and kind == "replace_helper"):
        print("  baseline (pristine tree):", flush=True)
        rec["results"]["baseline_pristine"] = run_suite(wt, module, op, a.backends, plugins, a.timeout)
    repro = a._repro.get(op)
    if repro:
        rec["repro"]["script"] = str(repro)
        rec["repro"]["pristine"] = run_repro(wt, repro, a.backends, a.timeout)

    # ---- edit the module
    new_src, hinfo = insert_helper(mod_src, op, module, code, task.get("remove_names", []))
    rec["helper"] = hinfo
    Path(wt, mod_rel).write_text(new_src)
    # ---- edit the tests
    test_src = Path(wt, test_rel).read_text()
    op_names = {op} | set(hinfo["op_classes"])
    if a.no_test_params:
        tinfo = {"parameterized": [], "unchanged": [{"test": "*", "reason": "--no-test-params"}],
                 "constant_added": False, "imports_added": []}
    else:
        new_test, tinfo = parameterize_tests(test_src, op, op_names)
        Path(wt, test_rel).write_text(new_test)
    tinfo["exclusion_entries_renamed"] = exclusion_hits(module, tinfo["parameterized"], a._exclusions)
    tinfo["tf_free_list_updated"] = update_tf_free_list(wt, module, tinfo["parameterized"])
    left = [h for h in tinfo["exclusion_entries_renamed"] if "tf_free_ignored_tests.txt" not in h
            or not tinfo["tf_free_list_updated"]]
    if left:
        rec["notes"].append("parameterizing renames tests listed in backend exclusion lists; "
                            "update those lists together with this patch")
    if tinfo["tf_free_list_updated"]:
        rec["notes"].append("renamed tests updated in .github/workflows/config/tf_free_ignored_tests.txt "
                            "(they need TensorFlow as the reference and stay skipped in TF-free CI)")
    rec["tests"] = tinfo
    # ---- format (only when the pristine file is clean, so untouched lines never move)
    rec["lint"]["patched"] = {}
    for f in (mod_rel, test_rel):
        if rec["lint"]["pristine"][f]["check_ok"] and rec["lint"]["pristine"][f]["format_ok"]:
            ruff_fix(a.ruff, wt, f)
        else:
            rec["notes"].append(f"{f}: pristine file not ruff-clean with {rec['lint']['ruff']}; not reformatted")
        rec["lint"]["patched"][f] = ruff_clean(a.ruff, wt, f)

    print("  patched tree:", flush=True)
    rec["results"]["patched"] = run_suite(wt, module, op, a.backends, plugins, a.timeout)
    if repro:
        rec["repro"]["patched"] = run_repro(wt, repro, a.backends, a.timeout)

    diff = sh(["git", "-C", wt, "diff", "--no-color", "--no-ext-diff"], check=True).stdout
    numstat = sh(["git", "-C", wt, "diff", "--numstat"], check=True).stdout
    rec["lines"] = {}
    for line in numstat.strip().splitlines():
        add, rem, path = line.split("\t")
        rec["lines"][path] = {"added": int(add), "removed": int(rem)}
    rec["lines"]["total"] = {"added": sum(v["added"] for v in rec["lines"].values()),
                             "removed": sum(v["removed"] for v in rec["lines"].values())}
    patch_path = Path(a.out, f"{op}.patch")
    patch_path.write_text(diff)
    reset_worktree(wt, a.commit)
    rec["applies_cleanly"] = sh(["git", "-C", wt, "apply", "--check", str(patch_path)]).returncode == 0
    rec["verdict"], rec["verdict_reasons"] = verdict_of(rec)
    rec["patch"] = str(patch_path)
    Path(a.out, f"{op}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"  -> {rec['verdict']} {rec['lines']['total']} {rec['verdict_reasons'][:3]}", flush=True)
    return rec


# ------------------------------------------------------------------ index
def cell(per, b):
    r = per.get(b)
    if not r:
        return "-"
    if r["run_error"]:
        return "ERR"
    return f"{r['passed']}/{r['total']}"


def write_index(out_dir, backends):
    recs = []
    for p in sorted(Path(out_dir).glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and "op" in r and "results" in r:
            recs.append(r)
    hdr = ["op", "module", "kind", "+/-", "tests parameterized"] + backends + ["ruff", "verdict"]
    rows = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in recs:
        pat = r["results"].get("patched", {})
        lint_ok = all(v["check_ok"] and v["format_ok"] for v in r["lint"].get("patched", {}).values())
        cells = [f"[`{r['op']}`]({r['op']}.patch)", r["module"],
                 r.get("helper", {}).get("kind", "?").replace("_", " "),
                 f"+{r['lines']['total']['added']}/-{r['lines']['total']['removed']}",
                 str(len(r["tests"]["parameterized"]))]
        for b in backends:
            cells.append(f"{cell(pat.get('default_flag', {}), b)} · {cell(pat.get('forced_agnostic', {}), b)}")
        cells += ["clean" if lint_ok else "**issues**", f"**{r['verdict']}**"]
        rows.append("| " + " | ".join(cells) + " |")
    body = ["# Keras backend-agnostic op patches", "",
            f"Generated by `scripts/make_patches.py`. Keras commit `{recs[0]['commit'][:9] if recs else '?'}`. "
            "Backend cells: tests passed/run for `pytest keras/src/ops/<module>_test.py -k test_<op>` "
            "(names matching `test_<op>(_|$)`), **default flag · flag forced on** "
            "(`-p force_agnostic_plugin`). With the default flag, parameterized tests run both the "
            "`backend_specific` and `backend_agnostic` variants.", "", *rows, ""]
    for r in recs:
        body.append(f"## `{r['op']}` ({r['module']}, {r['task_id']}, sample {r['sample_id']})")
        h = r.get("helper", {})
        body.append(f"- helper: {h.get('kind')}, {h.get('placement')}; rerouted {h.get('rerouted')}; "
                    f"imports added {h.get('imports_added') or 'none'}")
        if h.get("other_native_references"):
            body.append(f"- other native references left as-is: {h['other_native_references']}")
        t = r["tests"]
        body.append("- tests parameterized: " + (", ".join(f"`{x['test']}` ({x['how']})" for x in t["parameterized"]) or "none")
                    + ("; `BACKEND_AGNOSTIC_OPS` constant added" if t.get("constant_added") else "")
                    + (f"; test imports added {t['imports_added']}" if t.get("imports_added") else ""))
        if t["unchanged"]:
            body.append("- tests left unchanged: " + ", ".join(f"`{x['test']}` ({x['reason']})" for x in t["unchanged"]))
        if t.get("exclusion_entries_renamed"):
            body.append(f"- exclusion-list entries renamed by parameterization: {t['exclusion_entries_renamed']}")
        base = r["results"].get("baseline_pristine")
        if base:
            body.append("- baseline (pristine tree): " + "; ".join(
                f"{b} {cell(base['default_flag'], b)} · {cell(base['forced_agnostic'], b)}" for b in backends))
        if r.get("repro", {}).get("script"):
            rp = r["repro"]
            body.append(f"- repro `{Path(rp['script']).name}` exit codes: pristine "
                        + ", ".join(f"{b}={v['exit_code']}" for b, v in rp.get("pristine", {}).items())
                        + "; patched " + ", ".join(f"{b}={v['exit_code']}" for b, v in rp.get("patched", {}).items()))
        for n in r.get("notes", []) + h.get("notes", []):
            body.append(f"- note: {n}")
        if r["verdict_reasons"]:
            body.append(f"- verdict reasons: {r['verdict_reasons']}")
        body.append("")
    Path(out_dir, "INDEX.md").write_text("\n".join(body))


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", required=True)
    p.add_argument("--completions", required=True)
    p.add_argument("--results", required=True, help="graded results JSONL (task_id, sample_id, passed)")
    p.add_argument("--repo", default="/tmp/agentA/keras")
    p.add_argument("--commit", default="5c5480d8")
    p.add_argument("--worktree", default=str(KOPS / "patch_wt"))
    p.add_argument("--out", default=str(KOPS / "patches"))
    p.add_argument("--splits", default="eval_queue", help="comma list, or 'all'")
    p.add_argument("--ops", default="", help="comma list of ops to restrict to")
    p.add_argument("--backends", default="numpy,jax,mlx,openvino")
    p.add_argument("--baseline", choices=["none", "fix", "all"], default="fix",
                   help="also run the tests on the pristine tree (default: only for helper fixes)")
    p.add_argument("--repro", action="append", default=[], help="OP=script.py, run pristine vs patched")
    p.add_argument("--no-test-params", action="store_true", help="leave tests unchanged")
    pinned = KOPS / ".tools/ruff-0.17.3/ruff-0.17.3.data/scripts/ruff"  # repo's pre-commit pin
    p.add_argument("--ruff", default=os.environ.get("KOPS_RUFF") or (str(pinned) if pinned.exists()
                                                                     else shutil.which("ruff") or "ruff"))
    p.add_argument("--exclusion-lists", default="/tmp/agentA/keras-*/excluded_tests.txt",
                   help="glob of backend exclusion lists to check for renamed tests")
    p.add_argument("--timeout", type=int, default=900)
    a = p.parse_args()
    a.backends = a.backends.split(",")
    a.worktree = str(Path(a.worktree).resolve())
    a.out = str(Path(a.out).resolve())  # `git -C <worktree> apply --check` resolves relative paths inside the worktree
    Path(a.out).mkdir(parents=True, exist_ok=True)
    a._repro = {}
    for spec in a.repro:
        op, _, script = spec.partition("=")
        a._repro[op] = Path(script).resolve()
    a._torch = torch_available()

    tasks = {t["task_id"]: t for t in map(json.loads, open(a.tasks))}
    comps = {(c["task_id"], c.get("sample_id", 0)): c for c in map(json.loads, open(a.completions))}
    chosen = {}
    for g in map(json.loads, open(a.results)):
        key = (g["task_id"], g.get("sample_id", 0))
        if not g.get("passed") or key not in comps or g["task_id"] not in tasks:
            continue
        if g["task_id"] not in chosen or key[1] < chosen[g["task_id"]][0][1]:
            chosen[g["task_id"]] = (key, g)
    splits = None if a.splits == "all" else set(a.splits.split(","))
    ops = set(filter(None, a.ops.split(",")))
    todo = [(tasks[tid], comps[key], g) for tid, (key, g) in sorted(chosen.items())
            if (splits is None or tasks[tid].get("split") in splits)
            and (not ops or tasks[tid]["op"] in ops)]
    # A fallback that calls the native op it replaces passes Keras's tests (every test backend has the
    # native op) but implements nothing for a backend without it: never turn one into a patch.
    from op_verifier import native_passthrough
    kept = []
    for task, comp, g in todo:
        hits = native_passthrough(extract_code_and_spec(comp["raw_output"])[0], task["op"])
        if hits:
            print(f"== {task['op']}: refused, the fallback calls the native op {sorted(set(hits))}", flush=True)
        else:
            kept.append((task, comp, g))
    todo = kept
    print(f"{len(chosen)} tasks with a passing completion; {len(todo)} selected "
          f"(splits={a.splits}, ops={a.ops or 'all'})", flush=True)
    head = ensure_worktree(a.repo, a.worktree, a.commit)
    wt_repo = sh(["git", "-C", a.worktree, "rev-parse", "--show-toplevel"], check=True).stdout.strip()
    if Path(wt_repo).resolve() in (Path(a.repo).resolve(), (KOPS / "keras_wt").resolve()):
        raise SystemExit(f"refusing to modify {wt_repo}; use a dedicated worktree")
    a._exclusions = sorted(glob.glob(a.exclusion_lists)) + [
        str(Path(a.worktree, ".github/workflows/config/tf_free_ignored_tests.txt"))]
    summary = []
    for task, comp, g in todo:
        print(f"== {task['op']} ({task['module']}, {task['task_id']}, sample {comp.get('sample_id', 0)})", flush=True)
        try:
            rec = process(task, comp, g, a, head)
            summary.append((task["op"], rec["verdict"]))
        except PatchError as e:
            reset_worktree(a.worktree, a.commit)
            rec = {"op": task["op"], "module": task["module"], "task_id": task["task_id"],
                   "verdict": "not_patched", "error": str(e)}
            Path(a.out, f"{task['op']}.error.json").write_text(json.dumps(rec, indent=1) + "\n")
            print(f"  -> not patched: {e}", flush=True)
            summary.append((task["op"], "not_patched"))
    reset_worktree(a.worktree, a.commit)
    write_index(a.out, a.backends)
    print(json.dumps(dict(collections.Counter(v for _, v in summary))), flush=True)


if __name__ == "__main__":
    main()

"""Mine Keras's merged backend-agnostic op helpers into a gold dataset.

For every private `_<op>()` helper in keras/src/ops/{numpy,nn,math,linalg,image}.py
that contains the `config._use_backend_agnostic_ops()` guard, record:
  - the helper source (the target completion)
  - private sibling helpers/constants it uses (split into "added with it" vs "already existed")
  - the public op's signature + docstring (the spec)
  - the numpy-backend reference implementation, if one exists
  - the commit / PR / date that introduced it

Usage: python mine_gold.py <keras_repo> <out.jsonl>
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

MODULES = ["numpy", "nn", "math", "linalg", "image"]
GUARD = "_use_backend_agnostic_ops"

# Op -> PR number, from the tracking issue keras-team/keras#24167 (read 2026-12-08),
# plus PRs merged after the issue was last edited.
ISSUE_PRS = {
    "squareplus": 23405, "cbrt": 23419, "lgamma": 23541, "vsplit": 23567,
    "hsplit": 23570, "dsplit": 23627, "allclose": 23643, "angle": 23706,
    "deg2rad": 23722, "rad2deg": 23743, "fmax": 23759, "fmin": 23767,
    "fmod": 23776, "nanmin": 23778, "nanmax": 23778, "nanmedian": 23794,
    "nanargmin": 23803, "nanargmax": 23803, "nansum": 23854, "nanmean": 23867,
    "nancumsum": 23869, "nanprod": 23877, "nancumprod": 23877, "nanvar": 23879,
    "nanstd": 23886, "nanquantile": 23925, "nanpercentile": 24024,
    "argpartition": 24041, "array_split": 24093, "blackman": 24107,
    "corrcoef": 24110, "correlate": 24131, "diagflat": 24137,
    "divide_no_nan": 24158, "dstack": 24164, "empty_like": 24166,
    "exp2": 24168, "fabs": 24207, "fliplr": 24209, "flipud": 24210,
    "gcd": 24229, "geomspace": 24235, "hamming": 24241, "hanning": 24244,
    "histogram": 24344, "hypot": 24346, "inner": 24474, "i0": 24484,
}


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    ).stdout.strip()


def pr_commit(repo, pr):
    out = git(repo, "log", "--format=%H|%ad|%s", "--date=short",
              f"--grep=(#{pr})", "--fixed-strings")
    return out.splitlines()[-1] if out else ""


def pickaxe_commit(repo, needle, path):
    out = git(repo, "log", "--reverse", "--format=%H|%ad|%s", "--date=short",
              "-S", needle, "--", path)
    return out.splitlines()[0] if out else ""


def top_level_defs(tree):
    defs = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defs[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    defs[t.id] = node
    return defs


def names_used(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def strip_body(src_func_node, src):
    """Signature + docstring of a public op (body replaced by `...`)."""
    seg = ast.get_source_segment(src, src_func_node)
    lines = seg.splitlines()
    doc = ast.get_docstring(src_func_node, clean=False)
    head_end = src_func_node.body[0].lineno - src_func_node.lineno
    sig = "\n".join(lines[:head_end])
    decos = "".join(
        "@" + ast.get_source_segment(src, d) + "\n" for d in src_func_node.decorator_list
    )
    body = f'    """{doc}"""\n' if doc else ""
    return decos + sig + "\n" + body + "    ..."


def main(repo, out_path):
    repo = Path(repo)
    rows = []
    for mod in MODULES:
        path = f"keras/src/ops/{mod}.py"
        src = (repo / path).read_text()
        tree = ast.parse(src)
        defs = top_level_defs(tree)
        np_ref_path = repo / f"keras/src/backend/numpy/ops/{mod}.py"
        np_src = np_ref_path.read_text() if np_ref_path.exists() else ""
        np_defs = top_level_defs(ast.parse(np_src)) if np_src else {}
        for name, node in defs.items():
            if not (isinstance(node, ast.FunctionDef) and name.startswith("_")):
                continue
            seg = ast.get_source_segment(src, node)
            if GUARD not in seg:
                continue
            op = name[1:]
            helper_commit = ""
            if op in ISSUE_PRS:
                helper_commit = pr_commit(repo, ISSUE_PRS[op])
            if not helper_commit:
                helper_commit = pickaxe_commit(repo, f"def {name}(", path)
            sha, date, subject = (helper_commit.split("|", 2) + ["", "", ""])[:3]
            # private siblings this helper references
            deps_new, deps_existing = [], []
            for dep in sorted(names_used(node) - {name}):
                if dep in defs and dep.startswith("_") and dep[1:] not in ("",):
                    dnode = defs[dep]
                    dsrc = ast.get_source_segment(src, dnode)
                    needle = f"def {dep}(" if isinstance(dnode, ast.FunctionDef) else f"{dep} = "
                    first = pickaxe_commit(repo, needle, path).split("|")[0]
                    item = {"name": dep, "source": dsrc}
                    (deps_new if first == sha else deps_existing).append(item)
            public = defs.get(op)
            rows.append({
                "op": op,
                "module": mod,
                "helper_name": name,
                "helper_source": seg,
                "deps_added_with_helper": deps_new,
                "deps_existing": [d["name"] for d in deps_existing],
                "public_spec": strip_body(public, src) if isinstance(public, ast.FunctionDef) else "",
                "numpy_backend_ref": ast.get_source_segment(np_src, np_defs[op])
                if op in np_defs else "",
                "commit": sha[:10],
                "date": date,
                "subject": subject,
                "pr": int(m.group(1)) if (m := re.search(r"#(\d{4,6})", subject)) else None,
            })
    rows.sort(key=lambda r: (r["date"] or "0000", r["op"]))
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} helpers -> {out_path}")
    for r in rows:
        print(f'{r["date"]}  {r["module"]:6s} {r["op"]:16s} PR#{r["pr"]}  '
              f'lines={r["helper_source"].count(chr(10))+1:3d}  '
              f'new_deps={[d["name"] for d in r["deps_added_with_helper"]]}  '
              f'np_ref={"y" if r["numpy_backend_ref"] else "n"}')


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

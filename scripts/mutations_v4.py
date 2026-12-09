"""Extra code mutations for v4 repair rows (run 3).

Each mutation turns a verified helper into a plausible wrong one of a kind seen in the held-out v1 error
analysis (runs/r1_heldout_error_analysis.md); synth_build.py keeps a mutation only if the verifier rejects it,
and the repair row pairs the wrong code and the verifier's report with the verified code.

Families (the analysis group each one addresses):
  forward  - wrong formula: swapped operands, rescaled constant, related-op swap, keepdims flip
  boundary - stability guard: inner `where` removed (single-where NaN gradients)
  api      - invalid backend.ops call: wrong namespace, invalid keyword argument
  hygiene  - code that does not run: undefined name
  dtype    - dtype rules: hard-coded float32, result_type without float promotion
No Keras-op (headline) answer or failure was used to design these.
"""
import re

FAMILY = {
    "swap_operands": "forward", "rescale_constant": "forward", "related_op_swap": "forward",
    "keepdims_flip": "forward", "single_where": "boundary", "wrong_namespace": "api",
    "invalid_kwarg": "api", "undefined_name": "hygiene", "hardcode_float32": "dtype",
    "no_float_promotion": "dtype",
}

_CALL = re.compile(r"backend\.ops\.numpy\.(\w+)\(")
RELATED = {"log1p": "log", "expm1": "exp", "log": "log1p", "exp": "expm1", "sin": "cos", "cos": "sin",
           "arctan": "tanh", "tanh": "arctan", "sqrt": "square", "square": "sqrt", "maximum": "minimum",
           "minimum": "maximum", "sum": "mean", "mean": "sum"}


def _body_start(lines):
    """Index of the first line after the native-op fallback (def + if + return)."""
    for i, l in enumerate(lines):
        if "_use_backend_agnostic_ops" in l:
            return i + 2
    return 1


def _split_args(s, start):
    """Given s[start] just after '(', return (end_index_of_matching_paren, [arg strings])."""
    depth, args, cur, i = 0, [], [], start
    while i < len(s):
        c = s[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                args.append("".join(cur).strip())
                return i, args
            depth -= 1
        if c == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    return None, None


def _body(code):
    lines = code.splitlines()
    b = _body_start(lines)
    return lines, b


def swap_operands(code):
    lines, b = _body(code)
    for i in range(b, len(lines)):
        for m in re.finditer(r"backend\.ops\.numpy\.(subtract|divide)\(", lines[i]):
            end, args = _split_args(lines[i], m.end())
            if end is None or len(args) != 2 or args[0] == args[1]:
                continue
            lines[i] = lines[i][:m.end()] + f"{args[1]}, {args[0]}" + lines[i][end:]
            return "\n".join(lines)
    return None


def rescale_constant(code):
    lines, b = _body(code)
    for i in range(b, len(lines)):
        if "where(" in lines[i] and "ones_like" in lines[i]:
            continue
        for m in re.finditer(r"(?<![\w.])(\d+\.\d+(?:e-?\d+)?)(?![\w.])", lines[i]):
            v = float(m.group(1))
            if v in (0.0, 1.0):
                continue
            new = repr(v * 10.0)
            lines[i] = lines[i][:m.start()] + new + lines[i][m.end():]
            return "\n".join(lines)
    return None


def related_op_swap(code):
    lines, b = _body(code)
    for i in range(b, len(lines)):
        for m in _CALL.finditer(lines[i]):
            f = m.group(1)
            if f in RELATED and not (f in ("sqrt", "square") and "where" in lines[i]):
                lines[i] = lines[i][:m.start(1)] + RELATED[f] + lines[i][m.end(1):]
                return "\n".join(lines)
    return None


def keepdims_flip(code):
    if "keepdims=True" not in code:
        return None
    return code.replace("keepdims=True", "keepdims=False", 1)


_SAFE = re.compile(r"^(\s*)(\w+) = backend\.ops\.numpy\.where\((\w+), (\w+), backend\.ops\.numpy\.(?:ones|zeros|full)_like\(\4\)(?:, [^)]*)?\)\s*$")


def single_where(code):
    lines = code.splitlines()
    for i, l in enumerate(lines):
        m = _SAFE.match(l)
        if m:
            lines[i] = f"{m.group(1)}{m.group(2)} = {m.group(4)}"
            return "\n".join(lines)
    return None


def wrong_namespace(code):
    lines, b = _body(code)
    for i in range(b, len(lines)):
        m = _CALL.search(lines[i])
        if m and m.group(1) not in ("where", "ones_like", "zeros_like"):
            lines[i] = lines[i][:m.start()] + f"backend.ops.{m.group(1)}(" + lines[i][m.end():]
            return "\n".join(lines)
    return None


def invalid_kwarg(code):
    lines, b = _body(code)
    for i in range(b, len(lines)):
        for m in re.finditer(r"backend\.ops\.numpy\.(sqrt|exp|log|log1p|expm1|square|sin|cos|tanh)\(", lines[i]):
            end, args = _split_args(lines[i], m.end())
            if end is None or len(args) != 1:
                continue
            lines[i] = lines[i][:end] + ", dtype=dtype" + lines[i][end:]
            return "\n".join(lines)
    return None


def undefined_name(code):
    lines = code.splitlines()
    ret = [i for i, l in enumerate(lines) if l.strip().startswith("return ") and i > _body_start(lines) - 1]
    if not ret:
        return None
    i = ret[-1]
    assigned = set(re.findall(r"^\s*(\w+) = ", "\n".join(lines[:i]), re.M))
    for name in sorted(assigned, key=len, reverse=True):
        if re.search(rf"\b{name}\b", lines[i]) and name != "dtype":
            lines[i] = re.sub(rf"\b{name}\b", f"{name}_safe", lines[i], count=1)
            return "\n".join(lines)
    return None


def hardcode_float32(code):
    new, n = re.subn(r"^(\s*dtype = )dtypes\.promote_to_float_dtype\(.*\)\s*$", r'\1"float32"', code, count=1, flags=re.M)
    return new if n else None


def no_float_promotion(code):
    new, n = re.subn(r"dtypes\.promote_to_float_dtype\((dtypes\.result_type\([^)]*\))\)", r"\1", code, count=1)
    if n:
        return new
    new, n = re.subn(r"dtypes\.promote_to_float_dtype\((\w+\.dtype)\)", r"\1", code, count=1)
    return new if n else None


ALL = [swap_operands, rescale_constant, related_op_swap, keepdims_flip, single_where, wrong_namespace,
       invalid_kwarg, undefined_name, hardcode_float32, no_float_promotion]


def mutations(t):
    """(name, code) pairs for every v4 mutation that applies to task t and changes its code."""
    out = []
    for fn in ALL:
        try:
            m = fn(t["code"])
        except Exception:
            m = None
        if m and m != t["code"]:
            out.append((fn.__name__, m))
    return out

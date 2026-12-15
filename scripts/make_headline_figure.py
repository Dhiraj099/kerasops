"""Headline figure for the cards: base Qwen3.5-4B vs run 3 (and run 3 + verified@8), with Wilson 95% intervals.

Reads docs/NUMBERS.json (written by scripts/final_numbers.py), so the figure can't drift from the numbers sheet.

    python scripts/make_headline_figure.py      -> docs/headline.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
u = json.load(open(ROOT / "docs/NUMBERS.json"))["uncertainty"]

# reference palette, light mode: first three categorical slots (validated all-pairs); text inks; recessive grid
BASE, RUN3, V8 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
for f in font_manager.findSystemFonts():
    if "Inter" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK, "ytick.color": INK2})

panels = [
    ("Held-out synthetic ops (103)\ngraded by our 5 checks",
     [("Base\nQwen3.5-4B", u["heldout_v2"]["base4b"], BASE), ("KerasOps\n(run 3)", u["heldout_v2"]["r3"], RUN3)]),
    ("All 53 real Keras ops\nKeras's own tests, 4 backends; one greedy answer: p = 0.004",
     [("Base\nQwen3.5-4B", u["all53_strict"]["base4b"], BASE), ("KerasOps\n(run 3)", u["all53_strict"]["r3"], RUN3),
      ("KerasOps +\nverified@8", u["verified8_all53_r3"], V8)]),
    ("The 32 with no fallback upstream\npre-registered headline (greedy): p = 0.06",
     [("Base\nQwen3.5-4B", u["clean32_strict_base4b"], BASE), ("KerasOps\n(run 3)", u["clean32_strict_r3"], RUN3),
      ("KerasOps +\nverified@8", u["clean32_verified8_r3"], V8)]),
]

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=200, gridspec_kw={"width_ratios": [2, 3, 3], "wspace": 0.3})
W = 0.52
for ax, (title, bars) in zip(axes, panels):
    for i, (label, (k, n, ci), color) in enumerate(bars):
        h = 100 * k / n
        ax.bar(i, h, width=W, color=color, zorder=3, linewidth=0)
        lo, hi = ci
        ax.plot([i, i], [lo, hi], color=INK, lw=1.2, zorder=4, solid_capstyle="butt")
        ax.plot([i - 0.07, i + 0.07], [lo, lo], color=INK, lw=1.2, zorder=4)
        ax.plot([i - 0.07, i + 0.07], [hi, hi], color=INK, lw=1.2, zorder=4)
        ax.text(i, hi + 2.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, color=INK2)
        ax.text(i, hi + 2.5 + 6.5, f"{k}/{n}", ha="center", va="bottom", fontsize=11.5, fontweight="semibold", color=INK)
    ax.set_xlim(-0.6, len(bars) - 0.4)
    ax.set_ylim(0, 115)
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=9.5)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], fontsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(axis="both", length=0, pad=6)
    head, sub = title.split("\n")
    ax.text(0, 1.13, head, transform=ax.transAxes, fontsize=10.5, fontweight="semibold", color=INK, ha="left")
    ax.text(0, 1.06, sub, transform=ax.transAxes, fontsize=9, color=INK2, ha="left")

fig.subplots_adjust(top=0.78)
fig.text(0.06, 0.985, "KerasOps: ops whose generated fallback passes, base model vs fine-tuned", ha="left", va="top",
         fontsize=13, fontweight="semibold", color=INK)
fig.text(0.06, -0.075,
         "Whiskers: Wilson 95% intervals. Held-out checks: contract, values and dtypes on numpy, jax, mlx and openvino; "
         "gradients and JIT on jax.\nA Keras op passes only if every Keras test passes on numpy, jax, mlx and openvino. "
         "p: exact McNemar, base vs run 3. Run 3's 5 of 32 include 2 that Keras's tests accept but are wrong.\n"
         "verified@8 (8 samples, keep the first one our test-blind verifier accepts; all genuine) is a separate system result, "
         "not the headline. Source: docs/NUMBERS.md.", fontsize=8, color=INK2, ha="left", va="top", linespacing=1.45)
out = ROOT / "docs/headline.png"
fig.savefig(out, bbox_inches="tight", facecolor="white", pad_inches=0.25)
print("wrote", out)

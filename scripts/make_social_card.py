"""1280x640 share image (GitHub social preview, LinkedIn), from docs/NUMBERS.json.

    python scripts/make_social_card.py      -> docs/social_card.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
u = json.load(open(ROOT / "docs/NUMBERS.json"))["uncertainty"]
INK, INK2, RULE, TILE = "#191919", "#5c5c5c", "#e6e6e6", "#f6f6f4"
ACCENT = "#f47230"   # run 3's color in docs/headline.png

fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1280); ax.set_ylim(0, 640); ax.axis("off")
fig.patch.set_facecolor("white")
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]

ax.text(72, 548, "KerasOps", fontsize=46, fontweight="bold", color=INK, va="baseline")
ax.text(72, 494, "A 4B model that writes the backend-agnostic fallback a Keras 3 op needs,",
        fontsize=21, color=INK, va="baseline")
ax.text(72, 462, "graded by Keras's own tests on numpy, jax, mlx and openvino.", fontsize=21, color=INK, va="baseline")

h2, a53, c0 = u["heldout_v2"], u["all53_strict"], u["clean32_strict_base4b"]
c5 = u["clean32_strict_r3"]
tiles = [
    (f"{a53['base4b'][0]} → {a53['r3'][0]}", f"of {a53['r3'][1]} real Keras ops", "all Keras tests, 4 backends; 8 genuine"),
    (f"{c0[0]} → {c5[0]}", f"of {c5[1]} headline Keras ops", "pre-registered; 2 of the 5 wrong"),
    (f"{h2['base4b'][0]} → {h2['r3'][0]}", f"of {h2['r3'][1]} held-out ops", "synthetic tasks, our 5 checks"),
]
x0, w, gap, y0, h = 72, 362, 26, 190, 210
for i, (big, unit, note) in enumerate(tiles):
    x = x0 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=14", fc=TILE, ec=RULE, lw=1.2))
    ax.text(x + 28, y0 + h - 78, big, fontsize=44, fontweight="bold", color=ACCENT, va="baseline")
    ax.text(x + 28, y0 + h - 122, unit, fontsize=17, color=INK, va="baseline")
    ax.text(x + 28, y0 + 34, note, fontsize=13, color=INK2, va="baseline")

ax.plot([72, 1208], [140, 140], color=RULE, lw=1.2)
ax.text(72, 92, "Fine-tuned with Adaption AutoScientist  ·  pre-registered  ·  open weights on Hugging Face and Kaggle",
        fontsize=15, color=INK2, va="baseline")
ax.text(72, 58, "huggingface.co/Bond789/kerasops-qwen3.5-4b-lora", fontsize=15, color=INK, va="baseline")
out = ROOT / "docs/social_card.png"
fig.savefig(out, dpi=100, facecolor="white")
print("wrote", out)

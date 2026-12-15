from style import *
# Lesson X7 figure: reading a paper in three passes, and the double-descent curve reproduced in the lesson.
# The right panel reruns cells 1 to 3 of the lesson (the cells' own code, read from the lesson page).
import io, os, re, sys, types, tempfile, contextlib
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

site = os.getcwd()
mdx = open(os.path.join(site, "src/pages/lessons/reading-papers-and-keeping-up.mdx")).read()
cells = re.findall(r'<Run title="[^"]*">\s*```python\n(.*?)```\s*</Run>', mdx, re.S)
os.chdir(tempfile.mkdtemp(prefix="x7fig-"))
ns = {"__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()):
    for c in cells[:3]:
        exec(c, ns); plt.close("all")
os.chdir(site)
summary = ns["summary"]

fig, axes = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw={"width_ratios": [1.15, 1]})
a = axes[0]
a.axis("off"); a.set_xlim(0, 12); a.set_ylim(0, 10)

def box(a, x, y, w, h, color, text="", alpha=0.18, fs=9.5, ha="center"):
    for fc, al in [(color, alpha), ("none", 1)]:
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15", fc=fc, ec=color, alpha=al, lw=1.2))
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.2
        a.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=INK)

def arrow(a, p, q, color=GREY):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.4))

a.set_title("Reading a paper in three passes", fontsize=11.5)
passes = [
    (7.0, BLUE, "Pass 1   5 to 10 minutes",
     "title, abstract, introduction, headings,\nconclusion; glance at figures and references",
     "the five Cs: category, context, correctness,\ncontributions, clarity"),
    (4.0, ORANGE, "Pass 2   up to an hour",
     "everything except proofs; every figure and table:\naxes, error bars, baselines; mark references",
     "the main idea and its evidence,\nwell enough to explain them"),
    (1.0, PURPLE, "Pass 3   several hours",
     "re-derive and re-implement; question every\nassumption; reproduce a small version",
     "the hidden assumptions, the weak points,\nand a result you have checked yourself"),
]
for y0, col, head, read, get in passes:
    box(a, 0.2, y0, 5.6, 2.3, col, "", fs=9.2)
    a.text(0.45, y0 + 1.85, head, fontsize=10, color=INK, weight="bold", va="center")
    a.text(0.45, y0 + 0.85, read, fontsize=9, color=INK, va="center")
    box(a, 6.6, y0 + 0.25, 5.2, 1.8, col, get, alpha=0.08, fs=9)
    arrow(a, (5.85, y0 + 1.15), (6.55, y0 + 1.15), col)
a.text(3.0, 9.65, "what you read", fontsize=9.5, color=GREY, ha="center", style="italic")
a.text(9.2, 9.65, "what you come away with", fontsize=9.5, color=GREY, ha="center", style="italic")
for y0, t in [(7.0, "worth more time?  most papers stop here"), (4.0, "worth more time?  only the papers central to your work")]:
    a.text(3.0, y0 - 0.35, t, fontsize=8.8, color=GREY, ha="center", va="center", style="italic")

a = axes[1]
for size, col in [(250, ORANGE), (500, BLUE)]:
    s = summary.loc[size]
    a.fill_between(s.index, 100 * s["min"], 100 * s["max"], color=col, alpha=0.2, lw=0)
    a.plot(s.index, 100 * s["mean"], "-o", ms=3.5, color=col, label=f"n = {size} training images")
    a.axvline(size, color=col, ls="--", lw=1)
    a.text(size * 1.06, 93, f"N = {size}", color=col, fontsize=9, va="top")
a.set_xscale("log"); a.set_ylim(0, 100); a.grid(axis="x", visible=False)
a.set_xlabel("number of random features N (log scale)"); a.set_ylabel("test error (%)")
a.set_title("Double descent, reproduced: the peak sits at N = n", fontsize=11.5)
a.legend(loc="center right", fontsize=9.2)
plt.tight_layout()
save(fig, "x7-reading")

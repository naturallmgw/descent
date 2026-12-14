from style import *
# Lesson T1 figure: a notebook is a document plus a kernel; hidden state when cells run out of order;
# the load, clean, explore, model loop.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), gridspec_kw={"width_ratios": [1.2, 1.0, 1.0]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def box(a, x, y, w, h, text, color, size=9, alpha=0.15, family="monospace", ha="center"):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                               facecolor=color, alpha=alpha, edgecolor=color, lw=1.3))
    tx = x if ha == "center" else x - w / 2 + 0.2
    a.text(tx, y, text, fontsize=size, ha=ha, va="center", color=INK, family=family)

def arrow(a, p, q, rad=0.0, color=GREY, ls="-", lw=1.5):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, linestyle=ls,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=4))

def note(a, x, y, text, color=INK, size=8.8, ha="center"):
    a.text(x, y, text, fontsize=size, ha=ha, va="center", color=color)

# ---- 1: the document and the kernel
a = axes[0]
note(a, 2.6, 9.55, "the notebook file (.ipynb, JSON)", GREY, 9)
box(a, 2.6, 8.55, 4.6, 0.9, "# Café sales", PURPLE, size=9, family="DejaVu Sans")
box(a, 2.6, 7.1, 4.6, 1.3, "In [1]:  prices = [120, 135]\n         len(prices)", BLUE, size=8.5, ha="left")
box(a, 2.6, 5.95, 4.6, 0.6, "Out[1]: 2", BLUE, size=8.5, alpha=0.06, ha="left")
box(a, 2.6, 4.6, 4.6, 1.3, "In [2]:  import pandas as pd\n         df = pd.read_csv(...)", BLUE, size=8.5, ha="left")
box(a, 2.6, 3.45, 4.6, 0.6, "(a table)", BLUE, size=8.5, alpha=0.06, ha="left")
note(a, 2.6, 2.4, "markdown cells, code cells,\nand the outputs saved with them", GREY, 8.6)

note(a, 8.0, 9.55, "the kernel (a Python process)", GREY, 9)
a.add_patch(FancyBboxPatch((6.4, 3.0), 3.2, 5.9, boxstyle="round,pad=0.02,rounding_size=0.2",
                           facecolor=TEAL, alpha=0.12, edgecolor=TEAL, lw=1.4))
note(a, 8.0, 8.4, "namespace", TEAL, 9)
for k, line in enumerate(["prices → [120, 135]", "pd → module pandas", "df → DataFrame",
                          "_ → 2", "In, Out → history"]):
    a.text(6.7, 7.6 - 0.85 * k, line, fontsize=8.5, family="monospace", color=INK, va="center")
arrow(a, (4.95, 7.3), (6.35, 7.3), color=BLUE)
note(a, 5.65, 7.75, "run", BLUE, 8.5)
arrow(a, (6.35, 5.95), (4.95, 5.95), color=TEAL)
note(a, 5.65, 6.4, "result", TEAL, 8.5)
note(a, 5.0, 1.2, "the page shows code and saved outputs; the variables live only in the kernel,\n"
     "and disappear when it restarts", INK, 8.8)
a.set_title("a notebook is a document plus a kernel", fontsize=10.5)

# ---- 2: hidden state
a = axes[1]
note(a, 3.0, 9.55, "cells, top to bottom", GREY, 9)
rows = [("[1]", "prices = [120, 120, 135]", BLUE), ("[2]", "discount = 0.10", ORANGE),
        ("[5]", "mean × (1 − discount)\n→ 93.75", PINK), ("[4]", "discount = 0.25", ORANGE)]
for k, (n, src, col) in enumerate(rows):
    y = 8.4 - 1.55 * k
    note(a, 0.45, y, n, col, 9.5)
    box(a, 3.6, y, 5.0, 1.15, src, col, size=8.5)
note(a, 8.4, 9.55, "kernel", GREY, 9)
box(a, 8.4, 6.0, 2.6, 1.0, "discount\n= 0.25", TEAL, size=9)
arrow(a, (7.1, 5.8), (6.15, 5.25), color=TEAL, rad=0.2)
note(a, 8.4, 5.0, "[5] reads it", TEAL, 8.4)
note(a, 5.0, 2.1, "run out of order, the output under [5] was computed with 0.25,\n"
     "though the cell above it says 0.10. The numbers [1] [2] [5] [4] give it away.", INK, 8.6)
note(a, 5.0, 0.9, "fix: Restart & Run All, top to bottom", TEAL, 9.2)
a.set_title("hidden state: the page and the kernel disagree", fontsize=10.5)

# ---- 3: the workflow loop
a = axes[2]
pts = {"load": (2.2, 7.6), "clean": (7.8, 7.6), "explore": (7.8, 3.6), "model": (2.2, 3.6)}
cols = {"load": BLUE, "clean": ORANGE, "explore": PURPLE, "model": TEAL}
subs = {"load": "read the raw file;\nnever edit it", "clean": "types, spellings, dates,\nduplicates, checks",
        "explore": "summaries, groups,\nplots, questions", "model": "a baseline first,\nthen a model"}
for k, (x, y) in pts.items():
    box(a, x, y, 3.4, 1.7, "", cols[k], alpha=0.14)
    note(a, x, y + 0.4, k, cols[k], 11)
    note(a, x, y - 0.35, subs[k], INK, 8.3)
arrow(a, (3.95, 7.6), (6.05, 7.6))
arrow(a, (7.8, 6.7), (7.8, 4.5))
arrow(a, (6.05, 3.6), (3.95, 3.6))
arrow(a, (6.6, 4.45), (6.6, 6.75), color=PINK, ls="--")
arrow(a, (2.2, 2.7), (2.2, 1.25), color=GREY)
note(a, 2.2, 0.85, "report the result", INK, 8.8)
arrow(a, (3.4, 4.45), (6.3, 6.75), color=PINK, ls="--", rad=-0.25)
note(a, 2.2, 5.6, "a problem found while\nexploring or modelling\nsends you back to cleaning", PINK, 8.2)
a.set_title("the data workflow is a loop, not a line", fontsize=10.5)

fig.tight_layout()
save(fig, "t1-notebook")

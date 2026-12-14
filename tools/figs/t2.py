from style import *
import numpy as np
# Lesson T2 figure: an ndarray is a header (dtype, shape, strides) over one block of memory;
# indexing pictures; a view shares memory, a copy does not.
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

fig, axes = plt.subplots(1, 3, figsize=(18, 6.6), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def note(a, x, y, text, color=INK, size=8.8, ha="center", family="DejaVu Sans"):
    a.text(x, y, text, fontsize=size, ha=ha, va="center", color=color, family=family)

def arrow(a, p, q, rad=0.0, color=GREY, lw=1.4):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))

def cell(a, x, y, w, h, text, color, alpha=0.15, size=8.5, edge=None):
    a.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=alpha, edgecolor="none"))
    a.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=edge or color, lw=1.0))
    if text != "":
        a.text(x + w / 2, y + h / 2, str(text), fontsize=size, ha="center", va="center", color=INK, family="monospace")

# ---- 1: header plus memory
a = axes[0]
a.add_patch(FancyBboxPatch((0.4, 6.6), 4.4, 2.6, boxstyle="round,pad=0.02,rounding_size=0.15",
                           facecolor=PURPLE, alpha=0.12, edgecolor=PURPLE, lw=1.3))
note(a, 2.6, 8.9, "the array object (header)", PURPLE, 9)
for k, line in enumerate(["dtype   = int64 (8 bytes)", "shape   = (3, 4)", "strides = (32, 8)", "data    → byte 0"]):
    note(a, 0.65, 8.35 - 0.48 * k, line, INK, 8.6, ha="left", family="monospace")

note(a, 7.4, 8.9, "how you see it: 3 rows × 4 columns", GREY, 9)
vals = np.arange(12).reshape(3, 4)
for i in range(3):
    for j in range(4):
        cell(a, 5.6 + 0.9 * j, 7.9 - 0.75 * i, 0.9, 0.75, vals[i, j], [BLUE, TEAL, ORANGE][i])

note(a, 5.0, 4.75, "how it is stored: one block of 96 bytes, row after row", GREY, 9)
w = 0.8
for k in range(12):
    cell(a, 0.2 + w * k, 3.6, w, 0.75, k, [BLUE, TEAL, ORANGE][k // 4])
    if k % 4 == 0:
        note(a, 0.2 + w * k, 3.3, f"{8 * k}", GREY, 7.5)
note(a, 0.2 + w * 12, 3.3, "96", GREY, 7.5)
arrow(a, (0.6, 4.45), (1.4, 4.45), rad=-0.6, color=INK)
note(a, 1.0, 5.15, "+8 bytes:\nnext column", INK, 7.8)
arrow(a, (0.6, 3.25), (3.8, 3.25), rad=0.35, color=PINK)
note(a, 2.2, 2.35, "+32 bytes: next row", PINK, 8.2)
note(a, 5.0, 1.25, "element [i, j] is at byte  i × 32 + j × 8\n"
     "transpose: swap the strides to (8, 32), shape (4, 3): no data moves", INK, 8.8)
a.set_title("an array is a header over one block of memory", fontsize=10.5)

# ---- 2: indexing pictures
a = axes[1]
m = np.arange(1, 21).reshape(4, 5)
panels = [
    (0.3, 5.3, "m[1, 3]", lambda i, j: i == 1 and j == 3, BLUE),
    (5.3, 5.3, "m[1:3, 2:]", lambda i, j: 1 <= i < 3 and j >= 2, TEAL),
    (0.3, 0.7, "m[::2, ::2]", lambda i, j: i % 2 == 0 and j % 2 == 0, ORANGE),
    (5.3, 0.7, "m[m % 3 == 0]", lambda i, j: m[i, j] % 3 == 0, PINK),
]
s = 0.8
for x0, y0, label, sel, col in panels:
    for i in range(4):
        for j in range(5):
            on = sel(i, j)
            cell(a, x0 + s * j, y0 + 2.9 - 0.72 * i, s, 0.72, m[i, j], col if on else GREY,
                 alpha=0.45 if on else 0.06, size=8, edge=col if on else GREY)
    note(a, x0 + 2.0, y0 + 3.95, label, INK, 9.5, family="monospace")
note(a, 2.3, 1.1, "slices with a step: still a view", GREY, 8.3)
note(a, 7.3, 1.1, "a mask: a copy, flattened to 1-D", GREY, 8.3)
note(a, 2.3, 5.7, "one element", GREY, 8.3)
note(a, 7.3, 5.7, "a rectangle: a view", GREY, 8.3)
a.set_title("indexing picks out parts of the grid", fontsize=10.5)

# ---- 3: view versus copy
a = axes[2]
note(a, 5.0, 9.3, "a = np.arange(8)", INK, 9.5, family="monospace")
for k in range(8):
    cell(a, 1.0 + 1.0 * k, 7.6, 1.0, 0.8, 99 if k == 2 else k, BLUE, alpha=0.45 if 2 <= k < 6 else 0.12)
note(a, 0.5, 8.0, "a", INK, 9.5, family="monospace")
a.add_patch(FancyBboxPatch((2.85, 6.1), 4.3, 0.8, boxstyle="round,pad=0.02,rounding_size=0.12",
                           facecolor=TEAL, alpha=0.15, edgecolor=TEAL, lw=1.2))
note(a, 5.0, 6.5, "s = a[2:6]   (new header, same bytes)", INK, 8.5, family="monospace")
arrow(a, (5.0, 6.9), (5.0, 7.55), color=TEAL)
note(a, 5.0, 5.55, "s[0] = 99  changes a[2] too", TEAL, 9)

note(a, 5.0, 4.4, "f = a[[2, 3, 4, 5]]   (new bytes)", INK, 8.5, family="monospace")
for k in range(4):
    cell(a, 3.0 + 1.0 * k, 3.1, 1.0, 0.8, [-1, 3, 4, 5][k], ORANGE, alpha=0.3)
note(a, 2.5, 3.5, "f", INK, 9.5, family="monospace")
note(a, 5.0, 2.35, "f[0] = -1  leaves a alone", ORANGE, 9)
note(a, 5.0, 1.1, "views: slices, .T, reshape (when it can)\ncopies: fancy and boolean indexing, .copy(), astype",
     INK, 8.8)
a.set_title("a view shares memory; a copy does not", fontsize=10.5)

fig.tight_layout()
save(fig, "t2-ndarray")

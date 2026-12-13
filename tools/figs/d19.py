from style import *
# Lesson D19 figure: how floating-point formats spend their bits; quantisation as rounding onto a grid;
# pruning and distillation as two ways to make a network smaller.
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
for a in axes: a.set_xlim(0, 10); a.set_ylim(0, 10); a.axis("off")

# Panel 1: bit layouts
a = axes[0]
rows = [("float32", 1, 8, 23, 8.2), ("bfloat16", 1, 8, 7, 5.9), ("float16", 1, 5, 10, 3.6), ("int8", 0, 0, 8, 1.3)]
unit = 9.4 / 32
for name, s, e, m, yy in rows:
    x = 0.3
    a.text(0.3, yy + 0.95, name, fontsize=9.5, color=INK, fontweight="bold")
    for n, col, lab in ((s, PINK, "sign"), (e, BLUE, "exponent"), (m, GOLD if name != "int8" else TEAL, "fraction" if name != "int8" else "whole number")):
        if n == 0: continue
        a.add_patch(Rectangle((x, yy), n * unit, 0.7, facecolor=col, edgecolor=INK, lw=0.6, alpha=0.85))
        if n * unit > 0.9: a.text(x + n * unit / 2, yy + 0.35, f"{n}", ha="center", va="center", fontsize=8, color=INK)
        x += n * unit
for i,(col,lab) in enumerate(((PINK,"sign"),(BLUE,"exponent"),(GOLD,"fraction"),(TEAL,"integer"))):
    a.add_patch(Rectangle((4.2+ (i%2)*2.9, 2.0-(i//2)*0.7), 0.35, 0.35, facecolor=col, edgecolor=INK, lw=0.5))
    a.text(4.7+(i%2)*2.9, 2.17-(i//2)*0.7, lab, fontsize=8, va="center", color=INK)
a.text(0.3, 0.2, "exponent bits set the range; fraction bits set the precision", fontsize=8.5, color=INK)
a.set_title("number formats: where the bits go", fontsize=10)

# Panel 2: quantisation onto a grid
a = axes[1]
r = np.random.default_rng(3); w = np.clip(r.normal(0, 1.1, 40), -3.4, 3.4)
xs = lambda v: 5 + v * 1.3
a.plot([0.4, 9.6], [7.0, 7.0], color=GREY, lw=1)
a.scatter(xs(w), np.full_like(w, 7.0), s=18, color=BLUE, zorder=3)
a.text(0.4, 7.8, "float weights", fontsize=9, color=INK)
scale = 3.4 / 7
levels = np.arange(-7, 8)
for k in levels:
    a.plot([xs(k * scale)] * 2, [3.6, 4.4], color=ORANGE, lw=1.2)
q = np.round(w / scale)
for wi, qi in zip(w[::3], q[::3]):
    a.add_patch(FancyArrowPatch((xs(wi), 6.8), (xs(qi * scale), 4.5), arrowstyle="-|>", mutation_scale=7, color=GREY, lw=0.7))
a.text(0.4, 2.6, "4-bit: 15 levels, −7 … 7, times one scale\nw ≈ scale × q,   q = round(w / scale)", fontsize=8.5, color=INK)
a.set_title("quantisation: round every weight\nto a few levels", fontsize=10)

# Panel 3: pruning and distillation
a = axes[2]
def net(a, x0, y0, sizes, gap, dropped=(), col=BLUE):
    pos = []
    for i, n in enumerate(sizes):
        ys = y0 + (np.arange(n) - (n - 1) / 2) * 0.55
        pos.append([(x0 + i * gap, yy) for yy in ys])
    rr = np.random.default_rng(1)
    for i in range(len(pos) - 1):
        for p in pos[i]:
            for q2 in pos[i + 1]:
                keep = rr.random() > (0.7 if "edges" in dropped else 0)
                if keep: a.plot([p[0], q2[0]], [p[1], q2[1]], color=GREY, lw=0.5, zorder=1)
    for layer in pos:
        for p in layer: a.add_patch(Circle(p, 0.16, facecolor=col, edgecolor=INK, lw=0.5, zorder=2))
net(a, 0.6, 7.3, (4, 5, 5, 3), 1.0)
a.text(2.1, 9.3, "large", ha="center", fontsize=9, color=INK)
net(a, 6.4, 7.3, (4, 5, 5, 3), 1.0, dropped=("edges",), col=TEAL)
a.text(7.9, 9.3, "pruned: most links removed", ha="center", fontsize=8.5, color=INK)
a.add_patch(FancyArrowPatch((4.0, 7.3), (6.1, 7.3), arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.2))
net(a, 1.2, 2.6, (4, 5, 5, 3), 0.8, col=BLUE)
net(a, 7.0, 2.6, (4, 3, 3), 0.8, col=PURPLE)
a.add_patch(FancyArrowPatch((4.0, 2.6), (6.7, 2.6), arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.2))
a.text(5.35, 3.1, "soft targets", ha="center", fontsize=8.5, color=INK)
a.text(2.4, 0.6, "teacher", ha="center", fontsize=9, color=INK); a.text(7.8, 0.6, "small student", ha="center", fontsize=9, color=INK)
a.set_title("pruning (top) and distillation (bottom)", fontsize=10)
save(fig, "d19-efficient")

from style import *
# Lesson D17 figure: message passing on a small graph; one layer gathers from neighbours,
# two layers reach two hops; a graph-level readout pools all nodes.
import numpy as np
from matplotlib.patches import FancyArrowPatch, Circle

pos = {0: (0, 0), 1: (-1.1, 0.7), 2: (1.1, 0.8), 3: (-0.9, -0.9), 4: (1.0, -0.8),
       5: (-2.2, 1.3), 6: (2.3, 1.4), 7: (-2.1, -1.6), 8: (2.2, -1.3), 9: (0.1, 2.1), 10: (3.2, 0.2)}
edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (2, 6), (3, 7), (4, 8), (1, 9), (2, 9), (6, 10), (8, 10)]
nbr = {1, 2, 3, 4}; two = {5, 6, 7, 8, 9}

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
def draw(a, colour, arrows=False):
    for i, j in edges:
        a.plot(*zip(pos[i], pos[j]), color=GREY, lw=1.0, zorder=1, alpha=0.7)
    for v, (x, y) in pos.items():
        a.add_patch(Circle((x, y), 0.27, facecolor=colour(v), edgecolor=INK, lw=0.8, zorder=3))
    if arrows:
        for u in nbr:
            (x1, y1), (x0, y0) = pos[u], pos[0]; d = np.hypot(x1 - x0, y1 - y0)
            a.add_patch(FancyArrowPatch((x1 - 0.3 * (x1 - x0) / d, y1 - 0.3 * (y1 - y0) / d), (x0 + 0.33 * (x1 - x0) / d, y0 + 0.33 * (y1 - y0) / d),
                                        arrowstyle="-|>", mutation_scale=12, color=ORANGE, lw=2.0, zorder=4))
    a.set_xlim(-3.0, 3.8); a.set_ylim(-3.6, 2.9); a.set_aspect("equal"); a.axis("off")

draw(axes[0], lambda v: ORANGE if v == 0 else (BLUE if v in nbr else "white"), arrows=True)
axes[0].set_title("one layer: each node gathers\nits neighbours' features", fontsize=10)
axes[0].text(0.4, -2.95, "h_v ← σ( W · Σ h_u / √(d_u d_v) )\nsum over v and its neighbours u", ha="center", fontsize=9, color=INK, va="top")
draw(axes[1], lambda v: ORANGE if v == 0 else (BLUE if v in nbr else (PURPLE if v in two else "white")))
for r_, c in ((1.75, BLUE), (2.75, PURPLE)):
    axes[1].add_patch(Circle(pos[0], r_, facecolor="none", edgecolor=c, lw=1.2, ls="--", alpha=0.8, clip_on=False))
axes[1].set_title("two layers: information\nfrom two hops away", fontsize=10)
axes[1].text(0.4, -2.95, "after k layers, a node has seen\nits k-hop neighbourhood", ha="center", fontsize=9, color=INK, va="top")
draw(axes[2], lambda v: TEAL)
axes[2].set_title("a graph-level task: pool every\nnode into one vector", fontsize=10)
axes[2].text(0.4, -2.95, "readout: mean or sum of all h_v,\nthen an ordinary classifier", ha="center", fontsize=9, color=INK, va="top")
save(fig, "d17-gnn")

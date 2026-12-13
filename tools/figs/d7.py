from style import *
# Lesson D7 figure: a 3×3 kernel sliding over a digit, and the feature map it produces.
import numpy as np
from matplotlib.patches import Rectangle, ConnectionPatch
from sklearn.datasets import load_digits
img = load_digits().images[0] / 16
K = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
out = np.zeros((6, 6))
for i in range(6):
    for j in range(6):
        out[i, j] = (img[i:i + 3, j:j + 3] * K).sum()

def grid(ax, vals, colour_of, text=None, fs=8):
    n, m = vals.shape
    for i in range(n):
        for j in range(m):
            col, a = colour_of(vals[i, j])
            ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, facecolor=col, alpha=a, edgecolor="none"))
            ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, facecolor="none", edgecolor=GRID, lw=0.6))
            if text is not None:
                ax.text(j + 0.5, n - 0.5 - i, text(vals[i, j]), ha="center", va="center", fontsize=fs)
    ax.set_xlim(-0.1, m + 0.1); ax.set_ylim(-0.1, n + 0.1); ax.set_aspect("equal"); ax.axis("off")

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(11, 3.9), gridspec_kw=dict(width_ratios=[8, 3.6, 6]))
grid(a1, img, lambda v: (BLUE, 0.9 * v), text=lambda v: f"{v:.1f}" if v > 0 else "", fs=7)
pi, pj = 2, 1                                                      # the highlighted window
a1.add_patch(Rectangle((pj, 8 - pi - 3), 3, 3, facecolor="none", edgecolor=ORANGE, lw=3))
a1.set_title("input: an 8×8 digit", fontsize=11)
grid(a2, K, lambda v: (ORANGE if v > 0 else PURPLE, 0.25 * abs(v)), text=lambda v: f"{v:+d}" if v else "0", fs=11)
a2.set_ylim(-2.5, 5.5); a2.set_title("kernel: 9 weights", fontsize=11)
a2.text(1.5, -1.2, "multiply each weight\nby the pixel under it,\nthen add up", ha="center", va="center", fontsize=9)
m = np.abs(out).max()
grid(a3, out, lambda v: (ORANGE if v > 0 else PURPLE, 0.85 * abs(v) / m), text=lambda v: f"{v:.1f}", fs=7.5)
a3.add_patch(Rectangle((pj, 6 - pi - 1), 1, 1, facecolor="none", edgecolor=ORANGE, lw=3))
a3.set_ylim(-1.1, 7.1); a3.set_title("feature map: 6×6", fontsize=11)
a3.text(3, -0.7, "reading left to right, orange: a stroke starts, purple: it ends", ha="center", fontsize=8.5)
for xy_a, xy_b in [((pj + 3, 8 - pi - 1.5), (pj + 0.5, 6 - pi - 0.5))]:
    fig.add_artist(ConnectionPatch(xyA=xy_a, coordsA=a1.transData, xyB=xy_b, coordsB=a3.transData,
                                   arrowstyle="->", color=ORANGE, lw=1.6, connectionstyle="arc3,rad=-0.25"))
fig.tight_layout(); save(fig, "d7-conv")
print(out[pi, pj])

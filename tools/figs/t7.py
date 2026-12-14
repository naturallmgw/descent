from style import *
# Lesson T7 figure: the parts of a matplotlib figure; Anscombe's quartet (same statistics, different data).
import numpy as np
from matplotlib.patches import FancyBboxPatch

fig = plt.figure(figsize=(17, 6.2))
gs = fig.add_gridspec(2, 4, width_ratios=[1.55, 0.06, 1, 1], wspace=0.35, hspace=0.45)

# ---- left: anatomy of a figure
a = fig.add_subplot(gs[:, 0])
x = np.linspace(0, 10, 100)
a.plot(x, 2 + 0.6 * np.sin(x) + 0.15 * x, color=BLUE, label="line: Line2D")
rng = np.random.default_rng(3)
xs = rng.uniform(0.5, 9.5, 14)
a.scatter(xs, 1 + 0.2 * xs + rng.normal(0, 0.35, 14), color=ORANGE, s=30, label="markers: PathCollection", zorder=3)
a.set_xlim(0, 10); a.set_ylim(0, 5.2)
a.grid(color=GREY, alpha=0.2, lw=0.6)
a.set_title("Axes title"); a.set_xlabel("x axis label"); a.set_ylabel("y axis label")
a.legend(loc="upper left", fontsize=9)

def note(xy, xytext, text):
    a.annotate(text, xy=xy, xytext=xytext, fontsize=9.5, color=PURPLE, ha="center", annotation_clip=False,
               arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2),
               bbox=dict(boxstyle="round,pad=0.25", fc="none", ec=PURPLE, lw=0.8))
f = lambda t: 2 + 0.6 * np.sin(t) + 0.15 * t
ys = 1 + 0.2 * xs  # rough height of the markers
i = int(np.argmin(abs(xs - 6.5)))
pt = a.collections[0].get_offsets()[i]
note((6.3, 5.33), (8.4, 4.75), "set_title")
note((9.2, 0), (8.7, 1.15), "x axis: ticks,\nlabels, limits")
note((0.0, 3.4), (1.1, 3.85), "spine")
note((3.2, f(3.2)), (3.5, 4.05), "ax.plot(...)")
note(tuple(pt), (6.1, 0.55), "ax.scatter(...)")
fig.text(0.125, 0.985, "Figure: the whole canvas  ·  Axes: one plotting area inside it", fontsize=11,
         weight="bold", color=INK, ha="left")
fig.patches.append(FancyBboxPatch((0.105, 0.03), 0.36, 0.93, boxstyle="round,pad=0.005", transform=fig.transFigure,
                                  fc="none", ec=GREY, lw=1.2, ls="--"))

# ---- right: Anscombe's quartet
x123 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
data = [(x123, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
        (x123, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
        (x123, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
        ([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89])]
cols = [BLUE, ORANGE, TEAL, PINK]
for k, (xv, yv) in enumerate(data):
    xv, yv = np.array(xv, float), np.array(yv)
    ax = fig.add_subplot(gs[k // 2, 2 + k % 2])
    ax.scatter(xv, yv, color=cols[k], s=28, zorder=3)
    m, c = np.polyfit(xv, yv, 1)
    t = np.array([3, 20])
    ax.plot(t, c + m * t, color=GREY, lw=1.4)
    ax.set_xlim(2, 20); ax.set_ylim(2, 14)
    ax.grid(color=GREY, alpha=0.2, lw=0.6)
    ax.set_title(f"data set {k + 1}", fontsize=10.5)
    r = np.corrcoef(xv, yv)[0, 1]
    ax.text(2.8, 12.6, f"mean y {yv.mean():.2f}, r = {r:.2f}", fontsize=8.6, color=INK)
fig.text(0.735, 0.985, "Anscombe's quartet: four data sets, one set of summary numbers", fontsize=11,
         weight="bold", color=INK, ha="center")
save(fig, "t7-plotting")

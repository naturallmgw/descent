import numpy as np, matplotlib.pyplot as plt
from style import *

f = lambda x: x**3 - 3*x
x0 = 1.5; d = 3*x0**2 - 3
fig, ax = plt.subplots(figsize=(7.5, 4.4))
xs = np.linspace(-2.3, 2.6, 300)
ax.plot(xs, f(xs), color=INK, lw=2.2, label="f(x) = x³ − 3x")
for h, c in ((1.0, GOLD), (0.5, PURPLE), (0.2, PINK)):
    s = (f(x0+h) - f(x0)) / h
    ax.plot(xs, f(x0) + s*(xs-x0), color=c, lw=1.3, ls="--", label=f"secant, h = {h}: slope {s:.2f}")
    ax.plot([x0+h], [f(x0+h)], "o", color=c, ms=6)
ax.plot(xs, f(x0) + d*(xs-x0), color=ORANGE, lw=2.4, label=f"tangent: slope f'(1.5) = {d:.2f}")
ax.plot([x0], [f(x0)], "o", color=ORANGE, ms=8, zorder=5)
ax.set_ylim(-4, 6); ax.set_xlim(-2.3, 2.6); ax.legend(fontsize=9.5, loc="upper left", frameon=False)
ax.set_xlabel("x")
save(fig, "m4-tangent")

g = lambda x, y: x**2 + x*y + 3*y**2
gx = lambda x, y: 2*x + y
gy = lambda x, y: x + 6*y
X, Y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2, 2, 200))
fig, ax = plt.subplots(figsize=(7.5, 5))
cs = ax.contour(X, Y, g(X, Y), levels=[0.5, 1.5, 3, 5, 7.5, 10.5], cmap="viridis", linewidths=1.6)
ax.clabel(cs, fontsize=9)
for (px, py) in [(1, 1), (-2, 0.5), (2, -0.6), (-0.8, -1.2), (0.4, 1.5), (-2.4, -0.9)]:
    G = np.array([gx(px, py), gy(px, py)]); G = G / np.linalg.norm(G) * 0.6
    ax.arrow(px, py, *G, color=ORANGE, width=0.03, length_includes_head=True, zorder=5)
    ax.arrow(px, py, *(-G), color=BLUE, width=0.03, length_includes_head=True, zorder=5)
    ax.plot([px], [py], "o", color=INK, ms=4)
ax.plot([], [], color=ORANGE, lw=3, label="gradient: steepest uphill")
ax.plot([], [], color=BLUE, lw=3, label="minus gradient: steepest downhill")
ax.plot([0], [0], "*", color=PINK, ms=14, label="minimum")
ax.set_aspect("equal"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=9.5, frameon=False)
ax.set_title("g(x, y) = x² + xy + 3y²: arrows cross the contours at right angles", fontsize=11)
save(fig, "m4-contour")

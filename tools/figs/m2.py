import numpy as np, matplotlib.pyplot as plt
from style import *

# Least squares as projection in 3D: b is projected onto the plane spanned by A's columns
A = np.array([[2, 0.6], [0, 2], [0, 0]], float)
b = np.array([1.6, 1.4, 2.0], float)
x = np.linalg.solve(A.T @ A, A.T @ b); p = A @ x
fig = plt.figure(figsize=(6.4, 5))
ax = fig.add_subplot(projection="3d"); ax.set_proj_type("ortho")
s, t = np.meshgrid(np.linspace(-0.2, 1.3, 8), np.linspace(-0.2, 1.3, 8))
P = s[..., None] * A[:, 0] + t[..., None] * A[:, 1]
ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], color=BLUE, alpha=0.13, edgecolor=BLUE, linewidth=0.3)
def arr(v, c, lw=2.5, start=(0, 0, 0)):
    ax.quiver(*start, *(np.array(v) - np.array(start)), color=c, lw=lw, arrow_length_ratio=0.08)
arr(A[:, 0], BLUE); arr(A[:, 1], BLUE)
arr(b, ORANGE, 3); arr(p, TEAL, 3); arr(b, PINK, 2, start=p)
ax.text(*b * 1.04, "b", color=ORANGE, fontsize=13, weight="bold")
ax.text(p[0] + 0.1, p[1] + 0.1, -0.35, "Ax̂ = projection of b", color=TEAL, fontsize=11)
ax.text(b[0] + 0.12, b[1] + 0.1, 1.0, "error b − Ax̂,\nat right angles\nto the plane", color=PINK, fontsize=10)
ax.text(2.05, -0.1, 0.05, "column 1", color=BLUE, fontsize=10); ax.text(0.65, 2.05, 0.05, "column 2", color=BLUE, fontsize=10)
ax.text(1.5, 2.6, 0.0, "the plane of all Ax", color=BLUE, fontsize=10)
ax.view_init(elev=22, azim=-58); ax.set_box_aspect((1, 1, 0.75)); ax.set_xlim(0, 2.4); ax.set_ylim(0, 2.6); ax.set_zlim(0, 2.2)
for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.pane.fill = False; a.pane.set_edgecolor(GRID)
ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2]); ax.set_zticks([0, 1, 2])
save(fig, "m2-proj")

# Three kinds of 2x2 system
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
xs = np.linspace(-1, 5, 50)
cases = [("One solution", [(1, 1, 4), (1, -1, 0)]), ("No solution (parallel)", [(1, 1, 4), (1, 1, 2)]), ("Infinitely many (same line)", [(1, 1, 4), (2, 2, 8)])]
for ax, (title, eqs) in zip(axs, cases):
    for k, (a1, a2, c) in enumerate(eqs):
        ax.plot(xs, (c - a1 * xs) / a2, color=[BLUE, ORANGE][k], lw=[3, 2][k], ls=["-", "--"][k], label=f"{a1}x + {a2 if a2 != -1 else '−'}{'' if abs(a2) == 1 else ''}y = {c}".replace("+ −", "− ").replace(" 1y", " y").replace("1x", "x"))
    if title.startswith("One"): ax.plot(2, 2, "o", color=PINK, ms=9, zorder=5); ax.annotate("(2, 2)", (2, 2), (2.3, 2.6), color=PINK)
    ax.set_xlim(-1, 5); ax.set_ylim(-1, 5); ax.set_title(title); ax.legend(loc="upper right", fontsize=9.5); ax.set_aspect("equal")
save(fig, "m2-systems")

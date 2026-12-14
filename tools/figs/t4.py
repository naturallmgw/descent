from style import *
import numpy as np
# Lesson T4 figure: a matrix moves the grid; solving A x = b; the SVD as rotate, stretch, rotate; a seeded generator.
from matplotlib.patches import FancyBboxPatch, Polygon

fig, axes = plt.subplots(1, 4, figsize=(19, 5.0), gridspec_kw={"width_ratios": [1, 1, 1.0, 1.1]})

# ---- 1: a matrix moves the grid
a = axes[0]
A = np.array([[1.5, 0.5], [0.3, 1.0]])
for k in np.arange(-2, 3):
    for p, q in (([k, k], [-2, 2]), ([-2, 2], [k, k])):
        a.plot(p, q, color=GREY, lw=0.6, alpha=0.5)
        pts = A @ np.array([p, q])
        a.plot(pts[0], pts[1], color=BLUE, lw=0.9, alpha=0.55)
sq = A @ np.array([[0, 1, 1, 0], [0, 0, 1, 1]])
a.add_patch(Polygon(sq.T, closed=True, facecolor=ORANGE, alpha=0.35, edgecolor=ORANGE))
a.annotate("", xy=A[:, 0], xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=PINK, lw=2.2))
a.annotate("", xy=A[:, 1], xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.2))
a.text(1.55, 0.05, "A e₁ = first column", color=PINK, fontsize=9)
a.text(-0.2, 1.25, "A e₂ = second column", color=TEAL, fontsize=9, ha="center")
a.text(0.0, -2.3, "the unit square's area becomes det A = 1.35", fontsize=9, ha="center", color=INK)
a.set_xlim(-2.6, 2.6); a.set_ylim(-2.6, 2.2); a.set_aspect("equal"); a.axis("off")
a.set_title("a matrix moves the whole grid", fontsize=11)

# ---- 2: solving A x = b
a = axes[1]
x = np.linspace(-0.5, 4, 50)
a.plot(x, 5 - 2 * x, color=BLUE, lw=2)
a.plot(x, x - 1, color=ORANGE, lw=2)
a.plot(x, x + 1.2, color=GREY, lw=1.4, ls="--")
a.text(0.5, 4.3, "2x + y = 5", color=BLUE, fontsize=9.2)
a.text(0.3, -1.35, "x − y = 1", color=ORANGE, fontsize=9.2)
a.text(2.45, 3.05, "x − y = −1.2", color=GREY, fontsize=9.2)
a.plot([2], [1], "o", color=PINK, ms=8)
a.text(2.45, 0.62, "x = 2, y = 1\nnp.linalg.solve", color=PINK, fontsize=9, va="center")
a.set_xlim(-0.5, 4); a.set_ylim(-1.5, 4.8)
a.set_title("A x = b: where the equations meet", fontsize=11)

# ---- 3: SVD
a = axes[2]
t = np.linspace(0, 2 * np.pi, 120)
c = np.vstack([np.cos(t), np.sin(t)])
th = np.radians(35); U = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
ph = np.radians(-25); V = np.array([[np.cos(ph), -np.sin(ph)], [np.sin(ph), np.cos(ph)]])
S = np.diag([1.7, 0.6])
mark = np.array([[0, 1], [0, 0]])
steps = [("x", np.eye(2)), ("Vᵀ x: rotate", V.T), ("Σ Vᵀ x: stretch", S @ V.T), ("U Σ Vᵀ x = A x: rotate", U @ S @ V.T)]
offs = [(0, 0), (4.4, 0), (0, -4.9), (4.4, -4.9)]
for k, (name, M) in enumerate(steps):
    off = np.array([[offs[k][0]], [offs[k][1]]])
    e = M @ c + off
    a.plot(e[0], e[1], color=[GREY, BLUE, PURPLE, TEAL][k], lw=2)
    v1 = M @ V[:, 0]
    a.annotate("", xy=v1 + off[:, 0], xytext=off[:, 0], arrowprops=dict(arrowstyle="-|>", color=PINK, lw=1.8))
    a.text(off[0, 0], off[1, 0] - 1.55, name, fontsize=9.2, ha="center", color=INK)
a.text(2.2, 0, "→", fontsize=15, ha="center", va="center", color=GREY)
a.text(2.2, -4.9, "→", fontsize=15, ha="center", va="center", color=GREY)
a.annotate("", xy=(0.9, -2.9), xytext=(3.6, -1.9), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
a.text(-0.05, -3.95, "σ₁ = 1.7", fontsize=8.8, color=PURPLE, ha="center")
a.text(0.35, -5.95, "σ₂ = 0.6", fontsize=8.8, color=PURPLE, ha="center")
a.text(2.2, -7.1, "the arrow is V's first column; it lands on σ₁ times U's first", fontsize=8.6, color=GREY, ha="center")
a.set_xlim(-2.0, 6.4); a.set_ylim(-7.5, 1.4); a.set_aspect("equal"); a.axis("off")
a.set_title("the SVD: every matrix is rotate, stretch, rotate", fontsize=11)

# ---- 4: a seeded generator
a = axes[3]
a.set_xlim(0, 10); a.set_ylim(0, 10); a.axis("off")
def box(x, y, w, h, text, color, size=9):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=color, alpha=0.22, edgecolor=color, lw=1.3))
    a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK)
box(0.3, 7.6, 2.4, 1.2, "seed\n42", GOLD)
box(3.6, 7.6, 2.8, 1.2, "128-bit\nstate", PURPLE)
box(7.2, 7.6, 2.5, 1.2, "next\nnumber", TEAL)
for x0, x1 in ((2.85, 3.45), (6.55, 7.05)):
    a.annotate("", xy=(x1, 8.2), xytext=(x0, 8.2), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5))
a.annotate("", xy=(5.0, 7.45), xytext=(8.4, 7.45), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2, connectionstyle="arc3,rad=-0.4"))
a.text(6.7, 6.25, "each draw updates the state", fontsize=8.6, color=GREY, ha="center")
a.text(0.3, 4.9, "seed 42  →  dice: 1 5 4 3 3 6 1 5", fontsize=9, family="monospace", color=INK)
a.text(0.3, 4.0, "seed 42  →  dice: 1 5 4 3 3 6 1 5", fontsize=9, family="monospace", color=INK)
a.text(0.3, 3.1, "seed 43  →  a different stream", fontsize=9, family="monospace", color=GREY)
a.text(0.3, 1.6, "same seed, same numbers, on any computer:\nrandom, but repeatable", fontsize=9.2, color=INK)
a.set_title("a seeded random generator", fontsize=11)

fig.tight_layout()
save(fig, "t4-linalg")

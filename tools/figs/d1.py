from style import *
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

# d1-neuron: an artificial neuron
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.axis("off")
xs = [(1.0, 3.6, "$x_1$", "$w_1$"), (1.0, 2.2, "$x_2$", "$w_2$"), (1.0, 0.8, "$x_3$", "$w_3$")]
for x, y, lab, wl in xs:
    ax.add_patch(Circle((x, y), 0.38, fc="none", ec=BLUE, lw=2)); ax.text(x, y, lab, ha="center", va="center", fontsize=14)
    ax.add_patch(FancyArrowPatch((x + 0.4, y), (4.35, 2.2), arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.3))
    ax.text((x + 4.4) / 2, (y + 2.2) / 2 + 0.22, wl, ha="center", fontsize=13, color=ORANGE)
ax.add_patch(Circle((5.0, 2.2), 0.65, fc="none", ec=PURPLE, lw=2.4)); ax.text(5.0, 2.2, "$\\Sigma$", ha="center", va="center", fontsize=20)
ax.text(5.0, 3.25, "$z = w \\cdot x + b$", ha="center", fontsize=13)
ax.add_patch(FancyArrowPatch((4.95, 0.35), (5.0, 1.52), arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.3)); ax.text(5.0, 0.05, "bias $b$", ha="center", fontsize=12, color=ORANGE)
ax.add_patch(FancyArrowPatch((5.68, 2.2), (6.9, 2.2), arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.3))
ax.add_patch(plt.Rectangle((6.95, 1.6), 1.3, 1.2, fc="none", ec=TEAL, lw=2.4)); ax.text(7.6, 2.2, "$g(z)$", ha="center", va="center", fontsize=15)
ax.text(7.6, 3.05, "activation", ha="center", fontsize=11)
ax.add_patch(FancyArrowPatch((8.3, 2.2), (9.4, 2.2), arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.3)); ax.text(9.6, 2.2, "$a$", ha="center", va="center", fontsize=15)
save(fig, "d1-neuron")

# d1-xor: AND, OR are linearly separable; XOR is not, but two hidden units fix it
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5))
P = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
xx = np.linspace(-0.4, 1.4, 10)
for ax, (name, y, lines) in zip(axs, [("AND: one line works", [0, 0, 0, 1], [(1.5,)]), ("OR: one line works", [0, 1, 1, 1], [(0.5,)]), ("XOR: no single line works", [0, 1, 1, 0], [(0.5,), (1.5,)])]):
    for (p, c) in zip(P, y):
        ax.scatter(*p, s=170, color=ORANGE if c else BLUE, zorder=3, edgecolor=INK, lw=0.8)
    for (k,) in lines:
        ax.plot(xx, k - xx, color=PURPLE if name.startswith("XOR") else TEAL, lw=2, ls="--" if name.startswith("XOR") else "-")
    ax.set_xlim(-0.4, 1.4); ax.set_ylim(-0.4, 1.4); ax.set_aspect("equal"); ax.set_title(name, fontsize=11)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
axs[2].fill_between(xx, 0.5 - xx, 1.5 - xx, color=ORANGE, alpha=0.15, lw=0)
fig.tight_layout(); save(fig, "d1-xor")

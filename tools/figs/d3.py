from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(10, 3.8)); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
def box(x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc="none", ec=col, lw=2.2))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=12, weight="bold")
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=9.5)
def arrow(a, b, label=None, rad=0.0, off=(0, 0.17)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, color=INK, lw=1.4, connectionstyle=f"arc3,rad={rad}"))
    if label: ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], label, ha="center", fontsize=9.5)
box(0.1, 2.4, 1.6, 1.0, "Dataset", "example i", GREY)
box(2.3, 2.4, 1.8, 1.0, "DataLoader", "shuffled batches", BLUE)
box(4.7, 2.4, 1.6, 1.0, "Model", "forward", PURPLE)
box(6.9, 2.4, 1.4, 1.0, "Loss", "compare with y", ORANGE)
box(6.9, 0.4, 1.4, 1.0, "backward", "fill .grad", PINK)
box(4.7, 0.4, 1.6, 1.0, "Optimiser", "step, zero_grad", TEAL)
box(8.7, 1.4, 1.25, 1.0, "Validate", "each epoch", GOLD)
arrow((1.75, 2.9), (2.25, 2.9)); arrow((4.15, 2.9), (4.65, 2.9), "x, y")
arrow((6.35, 2.9), (6.85, 2.9), "ŷ"); arrow((7.6, 2.35), (7.6, 1.45), "L", off=(0.2, 0))
arrow((6.85, 0.9), (6.35, 0.9), "∇θL"); arrow((5.5, 1.45), (5.5, 2.35), "update θ", off=(0.5, 0))
arrow((8.35, 2.7), (8.9, 2.45), rad=-0.2)
ax.text(3.2, 1.55, "repeat for every batch\n= one epoch", ha="center", fontsize=10, style="italic")
ax.text(9.32, 1.05, "keep the\nbest weights", ha="center", va="top", fontsize=9)
save(fig, "d3-loop")

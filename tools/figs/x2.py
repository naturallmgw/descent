from style import *
# Lesson X2 figure: three ways to reuse a pretrained network; how to read a confusion matrix.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

fig, axes = plt.subplots(1, 2, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
for a in axes:
    a.axis("off")
a = axes[0]; a.set_xlim(0, 12); a.set_ylim(0, 10)

def box(x, y, w, h, color, text="", alpha=0.18, fs=9, weight="normal"):
    for fc, al in [(color, alpha), ("none", 1)]:
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15", fc=fc, ec=color, alpha=al, lw=1.2))
    if text:
        a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight)

def arrow(p, q, color=GREY, ls="-"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.4, ls=ls))

def network(x, y, colours, labels):
    for k, (c, lab) in enumerate(zip(colours, labels)):
        box(x + k * 1.25, y, 1.1, 0.8, c, lab, alpha=0.3, fs=8)

# pretraining
box(0.2, 8.4, 3.2, 1.1, BLUE, "lots of labelled images\nfrom related data", fs=9)
arrow((3.5, 8.95), (4.2, 8.95))
network(4.3, 8.55, [BLUE] * 4, ["layer 1", "layer 2", "layer 3", "head"])
a.text(9.4, 8.95, "pretrained network:\nlearns edges, strokes,\nshapes", fontsize=8.8, color=INK, va="center")
a.text(0.2, 7.55, "Then, with a few labelled images of YOUR task:", fontsize=10, color=INK, weight="bold")

rows = [("Use as it is", "only when the classes are the same", [BLUE] * 4, ["", "", "", ""], "nothing changes"),
        ("Freeze, new head", "train only the last layer", [GREY, GREY, GREY, ORANGE], ["frozen", "frozen", "frozen", "new"], "only the head learns"),
        ("Fine-tune", "update every weight, small steps", [ORANGE] * 4, ["updated", "updated", "updated", "updated"], "everything moves\na little")]
for i, (head, sub, cols, labs, need) in enumerate(rows):
    y = 5.9 - i * 1.75
    a.text(0.2, y + 0.55, head, fontsize=10, weight="bold", color=INK)
    a.text(0.2, y + 0.12, sub, fontsize=8.6, color=INK)
    network(4.3, y, cols, labs)
    a.text(9.4, y + 0.4, need, fontsize=9, color=INK, va="center")
for c, lab, xx in [(BLUE, "learned on related data", 0.3), (GREY, "kept fixed", 3.6), (ORANGE, "trained on your images", 5.9)]:
    a.add_patch(Rectangle((xx, 0.55), 0.35, 0.3, fc=c, alpha=0.6))
    a.text(xx + 0.5, 0.7, lab, va="center", fontsize=8.8, color=INK)
a.set_title("Transfer learning: start from a network that already sees", fontsize=11.5)

# ---- confusion matrix
a = axes[1]; a.set_xlim(-1.9, 4.6); a.set_ylim(-1.2, 4.6); a.set_aspect("equal")
cm = [[24, 0, 1], [3, 5, 2], [1, 1, 5]]
names = ["7", "1", "8"]
for i in range(3):
    for j in range(3):
        y = 2.6 - i
        c = TEAL if i == j else (PINK if cm[i][j] else GREY)
        a.add_patch(Rectangle((j, y), 1, 1, fc=c, alpha=0.25 if i == j else (0.18 if cm[i][j] else 0.05), ec=INK, lw=0.8))
        a.text(j + 0.5, y + 0.5, cm[i][j], ha="center", va="center", fontsize=13, color=INK, weight="bold" if i == j else "normal")
for k, n in enumerate(names):
    a.text(k + 0.5, 3.75, n, ha="center", fontsize=11, color=INK)
    a.text(-0.25, 3.1 - k, n, ha="right", va="center", fontsize=11, color=INK)
a.text(1.5, 4.2, "predicted digit", ha="center", fontsize=10, color=INK)
a.text(-0.85, 2.1, "true digit", rotation=90, ha="center", va="center", fontsize=10, color=INK)
a.add_patch(Rectangle((0, 1.6), 3, 1, fc="none", ec=ORANGE, lw=2.4))
a.text(3.15, 2.1, "row = all true 1s\nrecall = 5 / 10", fontsize=9.2, color=ORANGE, va="center")
a.add_patch(Rectangle((2, 0.6), 1, 3.0, fc="none", ec=PURPLE, lw=2.4, ls="--"))
a.text(2.5, 0.35, "column = everything called 8\nprecision = 5 / 8", fontsize=9.2, color=PURPLE, ha="center", va="top")
a.text(3.15, 3.2, "diagonal = right", fontsize=9.2, color=TEAL, va="center")
a.text(0, -0.15, "off the diagonal: which digit is mistaken for which", fontsize=9.2, color=PINK, va="center")
a.set_title("Reading a confusion matrix (example numbers)", fontsize=11.5)
fig.tight_layout()
save(fig, "x2-transfer")

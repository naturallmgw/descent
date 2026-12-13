from style import *
# Lesson D9 figure: IoU, what one grid cell of an anchor-free detector predicts, and the U-Net shape.
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.5, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 1.45]))
for a in (a1, a2, a3): a.set_aspect("equal"); a.axis("off")

# (a) IoU of two 10 x 10 boxes, one shifted 2 px right and 2 px down
a1.add_patch(Rectangle((12, 12), 8, 8, facecolor=PURPLE, alpha=0.35, edgecolor="none"))
a1.add_patch(Rectangle((10, 10), 10, 10, facecolor="none", edgecolor=BLUE, lw=2.5))
a1.add_patch(Rectangle((12, 12), 10, 10, facecolor="none", edgecolor=ORANGE, lw=2.5, ls="--"))
a1.text(15, 9.0, "true box", color=BLUE, ha="center", fontsize=10)
a1.text(17, 23.3, "predicted box", color=ORANGE, ha="center", fontsize=10)
a1.text(16, 16, "64", ha="center", va="center", fontsize=11, fontweight="bold")
a1.text(16, 27.5, "IoU = overlap ÷ union\n= 64 ÷ (100 + 100 − 64) = 0.47", ha="center", va="center", fontsize=10)
a1.set_xlim(6, 26); a1.set_ylim(30, 6); a1.set_title("Intersection over union", fontsize=11)

# (b) a 24 x 24 image cut into a 6 x 6 grid; the cell that holds a box centre predicts the box
x0, y0, x1, y1 = 5, 9, 15, 19; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; gx, gy = int(cx // 4), int(cy // 4)
for i in range(7):
    a2.plot([0, 24], [4 * i, 4 * i], color=GRID, lw=0.8); a2.plot([4 * i, 4 * i], [0, 24], color=GRID, lw=0.8)
a2.add_patch(Circle((cx, cy), 5, facecolor=ORANGE, alpha=0.3, edgecolor="none"))
a2.add_patch(Rectangle((4 * gx, 4 * gy), 4, 4, facecolor=TEAL, alpha=0.45, edgecolor=TEAL, lw=2))
a2.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor=ORANGE, lw=2.2))
a2.plot([cx], [cy], "o", color=INK, ms=4)
a2.add_patch(FancyArrowPatch((4 * gx, 4 * gy), (cx, cy), arrowstyle="->", mutation_scale=10, color=INK, lw=1.2))
a2.add_patch(FancyArrowPatch((x0, y1 + 1.2), (x1, y1 + 1.2), arrowstyle="<->", mutation_scale=10, color=INK, lw=1.2))
a2.add_patch(FancyArrowPatch((x1 + 1.2, y0), (x1 + 1.2, y1), arrowstyle="<->", mutation_scale=10, color=INK, lw=1.2))
a2.text(cx, y1 + 2.6, "w", ha="center", va="center", fontsize=10); a2.text(x1 + 2.4, cy, "h", ha="left", va="center", fontsize=10)
a2.text(12, 27.8, "the cell holding the centre predicts:\n'disc' with score p, offset, w and h", ha="center", va="center", fontsize=10)
a2.set_xlim(-1, 25); a2.set_ylim(30, -1); a2.set_title("One cell, one object (anchor-free)", fontsize=11)

# (c) U-Net: down the encoder, up the decoder, skips across
def blk(a, x, y, w, h, col, label):
    a.add_patch(Rectangle((x, y), w, h, facecolor=col, alpha=0.35, edgecolor=col, lw=1.5))
    a.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)
blk(a3, 0.0, 0.0, 1.4, 4.2, BLUE, "24×24\n8 ch")
blk(a3, 2.0, 1.8, 1.4, 3.0, BLUE, "12×12\n16 ch")
blk(a3, 4.2, 3.9, 1.6, 1.8, PURPLE, "6×6\n16 ch")
blk(a3, 6.6, 1.8, 1.4, 3.0, TEAL, "12×12\n16 ch")
blk(a3, 8.6, 0.0, 1.4, 4.2, TEAL, "24×24\n8 ch")
blk(a3, 10.5, 0.0, 1.2, 4.2, ORANGE, "label\nper\npixel")
def arr(a, p, q, style="->", col=INK, ls="-"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=col, lw=1.5, ls=ls))
arr(a3, (1.4, 3.6), (2.0, 4.0)); arr(a3, (3.4, 4.4), (4.2, 4.9)); arr(a3, (5.8, 4.9), (6.6, 4.4)); arr(a3, (8.0, 4.0), (8.6, 3.6)); arr(a3, (10.0, 2.1), (10.5, 2.1))
arr(a3, (1.4, 0.6), (8.6, 0.6), col=ORANGE, ls="--"); arr(a3, (3.4, 2.4), (6.6, 2.4), col=ORANGE, ls="--")
a3.text(5.0, 0.25, "skip: copy and concatenate", ha="center", fontsize=9, color=ORANGE)
a3.text(2.6, 6.4, "pool: see more,\nlose detail", ha="center", fontsize=9, va="center")
a3.text(7.6, 6.4, "upsample: back\nto full size", ha="center", fontsize=9, va="center")
a3.text(2.0, -0.7, "encoder", ha="center", fontsize=10, color=BLUE); a3.text(8.0, -0.7, "decoder", ha="center", fontsize=10, color=TEAL)
a3.set_xlim(-0.3, 12); a3.set_ylim(7.3, -1.4); a3.set_title("U-Net", fontsize=11)
fig.tight_layout(); save(fig, "d9-detseg")

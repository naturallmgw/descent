from style import *
# Lesson D12 figure: one attention head as a soft lookup; the GPT stack of pre-norm transformer blocks.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
for a in (a1, a2): a.set_aspect("equal"); a.axis("off")
def box(a, x, y, w, h, col, text, fs=10, alpha=0.3):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03,rounding_size=0.1", facecolor=col, alpha=alpha, edgecolor=col, lw=1.4))
    a.text(x, y, text, ha="center", va="center", fontsize=fs)
def arr(a, p, q, col=INK, lw=1.3, rad=0.0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=11, color=col, lw=lw, connectionstyle=f"arc3,rad={rad}"))

# (a) one head: the newest token's query is scored against every earlier key
a1.text(3.6, 5.3, "One attention head: a soft lookup", ha="center", fontsize=11, fontweight="bold")
toks = ["the", "red", "rays", "are", "bent"]; w = [0.05, 0.62, 0.21, 0.04, 0.08]
for j, t in enumerate(toks):
    x = 0.4 + 1.6 * j
    box(a1, x, 4.2, 1.2, 0.55, GREY, t)
    box(a1, x - 0.33, 3.05, 0.55, 0.45, TEAL, "k", fs=9.5); box(a1, x + 0.33, 3.05, 0.55, 0.45, PURPLE, "v", fs=9.5)
    arr(a1, (x, 3.9), (x, 3.32))
    a1.add_patch(plt.Rectangle((x - 0.45, 1.0), 0.9, 1.3 * w[j] / 0.62, facecolor=ORANGE, alpha=0.6, edgecolor=ORANGE))
    a1.text(x, 0.7, f"{w[j]:.2f}", ha="center", fontsize=9.5)
xq = 0.4 + 1.6 * 4
box(a1, xq + 1.35, 3.05, 0.6, 0.45, BLUE, "q", fs=9.5, alpha=0.45)
arr(a1, (xq + 0.55, 4.05), (xq + 1.3, 3.32), col=BLUE)
a1.text(-0.55, 3.05, "keys and\nvalues", ha="right", va="center", fontsize=9)
a1.text(-0.55, 1.6, "weights =\nsoftmax(q·k/√d)", ha="right", va="center", fontsize=9, color=ORANGE)
a1.text(3.6, -0.15, "output for “bent” = 0.05 v_the + 0.62 v_red + 0.21 v_rays + …", ha="center", fontsize=10)
a1.text(3.6, -0.75, "each token can look only at itself and earlier tokens (the causal mask)", ha="center", fontsize=9, color=GREY)
a1.set_xlim(-2.6, 9.0); a1.set_ylim(-1.4, 5.8)

# (b) the GPT stack
a2.text(2.5, 5.3, "A GPT: blocks of attention and MLP", ha="center", fontsize=11, fontweight="bold")
box(a2, 2.5, -0.9, 3.6, 0.5, GREY, "token embedding + position embedding", fs=9.5)
a2.add_patch(FancyBboxPatch((-0.3, -0.2), 5.1, 3.75, boxstyle="round,pad=0.05,rounding_size=0.15", facecolor="none", edgecolor=GRID, lw=1.4, ls="--"))
a2.text(5.0, 1.6, "× L\nblocks", ha="left", va="center", fontsize=10)
box(a2, 2.5, 0.35, 2.6, 0.45, GREY, "layer norm", fs=9.5)
box(a2, 2.5, 1.05, 3.4, 0.5, BLUE, "causal multi-head attention", fs=9.5, alpha=0.4)
box(a2, 2.5, 2.05, 2.6, 0.45, GREY, "layer norm", fs=9.5)
box(a2, 2.5, 2.75, 3.4, 0.5, TEAL, "MLP (d → 4d → d)", fs=9.5, alpha=0.4)
for y0, y1 in [(-0.65, 0.12), (0.58, 0.8), (1.3, 1.42), (1.68, 1.82), (2.28, 2.5), (3.0, 3.17)]: arr(a2, (2.5, y0), (2.5, y1))
for ys, yp in [(-0.05, 1.55), (1.7, 3.3)]:                       # the skip path around each sub-layer, joining at a +
    a2.plot([2.5, 0.75, 0.75], [ys, ys, yp], color=ORANGE, lw=1.6); arr(a2, (0.75, yp), (2.37, yp), col=ORANGE, lw=1.6)
    a2.add_patch(plt.Circle((2.5, yp), 0.13, facecolor="none", edgecolor=ORANGE, lw=1.6))
    a2.text(2.5, yp, "+", fontsize=11, color=ORANGE, ha="center", va="center", fontweight="bold")
a2.text(0.65, 0.75, "residual\nstream", fontsize=8.5, color=ORANGE, ha="right", va="center")
arr(a2, (2.5, 3.43), (2.5, 3.95))
box(a2, 2.5, 4.2, 3.6, 0.5, PURPLE, "layer norm → linear → softmax", fs=9.5, alpha=0.4)
a2.text(2.5, 4.75, "probabilities for the next token", ha="center", fontsize=9)
a2.set_xlim(-0.6, 6.2); a2.set_ylim(-1.4, 5.8)
fig.tight_layout(); save(fig, "d12-attn")

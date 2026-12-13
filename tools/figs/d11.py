from style import *
# Lesson D11 figure: text to ids to embedding rows; skip-gram's training pairs; an analogy as a parallelogram.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw=dict(width_ratios=[1.15, 1.25, 0.85]))
for a in (a1, a2, a3): a.set_aspect("equal"); a.axis("off")
def box(a, x, y, w, h, col, text, fs=10, alpha=0.3):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03,rounding_size=0.1", facecolor=col, alpha=alpha, edgecolor=col, lw=1.4))
    a.text(x, y, text, ha="center", va="center", fontsize=fs)
def arr(a, p, q, col=INK, lw=1.3, rad=0.0, ls="-"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=11, color=col, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"))

# (a) text -> tokens -> ids -> rows of the embedding table
a1.text(3.0, 4.3, "From text to vectors", ha="center", fontsize=11, fontweight="bold")
a1.text(3.0, 3.55, "“the red rays”", ha="center", fontsize=11)
toks, ids_ = ["the", "red", "rays"], [0, 57, 18]
for j, (t, i) in enumerate(zip(toks, ids_)):
    x = 1.2 + 1.8 * j
    box(a1, x, 2.6, 1.2, 0.55, BLUE, t); a1.text(x, 1.75, str(i), ha="center", fontsize=10.5, fontweight="bold")
    arr(a1, (3.0, 3.3), (x, 2.92), rad=0.0) if j == 1 else arr(a1, (3.0 + (x - 3.0) * 0.3, 3.3), (x, 2.92))
    arr(a1, (x, 2.3), (x, 2.0))
a1.text(-0.35, 2.6, "tokens", ha="right", va="center", fontsize=9); a1.text(-0.35, 1.75, "ids", ha="right", va="center", fontsize=9)
# embedding table
rows, cols, y0 = 7, 6, -2.6
for r in range(rows):
    for c in range(cols):
        hl = r == 3
        a1.add_patch(plt.Rectangle((0.6 + c * 0.6, y0 + (rows - 1 - r) * 0.42), 0.6, 0.42, facecolor=ORANGE if hl else "none", alpha=0.35 if hl else 1, edgecolor=GRID, lw=0.8))
a1.text(0.45, y0 + 3 * 0.42 + 0.21, "57", ha="right", va="center", fontsize=9, color=ORANGE, fontweight="bold")
arr(a1, (3.0, 1.55), (2.4, y0 + 3 * 0.42 + 0.45), col=ORANGE, lw=1.8)
a1.text(4.4, y0 + 3 * 0.42 + 0.21, "→ the vector\n   for “red”", va="center", fontsize=9.5, color=ORANGE)
a1.text(2.4, y0 - 0.45, "embedding table: one row per token,\nd numbers each, learned in training", ha="center", va="top", fontsize=9)
a1.set_xlim(-1.4, 6.4); a1.set_ylim(-4.1, 4.7)

# (b) skip-gram with negative sampling
a2.text(3.6, 4.3, "Skip-gram: predict the neighbours", ha="center", fontsize=11, fontweight="bold")
sent = ["the", "king", "said", "he", "saw", "the", "palace"]
for j, w in enumerate(sent):
    x = 0.2 + 1.15 * j; centre = j == 3; ctx = 1 <= j <= 5 and not centre
    col = PURPLE if centre else (TEAL if ctx else GREY)
    box(a2, x, 2.5, 1.0, 0.55, col, w, alpha=0.45 if centre else 0.3)
a2.annotate("", (0.2 + 1.15 * 1 - 0.5, 3.05), (0.2 + 1.15 * 5 + 0.5, 3.05), arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.2))
a2.text(3.65, 3.3, "window of 2 on each side", ha="center", fontsize=9, color=TEAL)
cx = 0.2 + 1.15 * 3
box(a2, cx, 1.35, 1.3, 0.55, PURPLE, "“he”  →  v", alpha=0.45)
arr(a2, (cx, 2.2), (cx, 1.65), col=PURPLE)
pos = ["king", "said", "saw", "the"]; negs = ["fish", "rome", "bees"]
for j, w in enumerate(pos):
    y = 0.3 - 0.5 * j
    a2.text(0.0, y, f"σ(v · u_{w})  → 1", fontsize=9.5, va="center", color=TEAL)
for j, w in enumerate(negs):
    y = 0.3 - 0.5 * j
    a2.text(4.6, y, f"σ(v · u_{w})  → 0", fontsize=9.5, va="center", color=PINK)
a2.text(1.2, 0.8, "real neighbours", ha="center", fontsize=9, color=TEAL)
a2.text(5.9, 0.8, "k random “noise” words", ha="center", fontsize=9, color=PINK)
a2.text(3.6, -2.75, "push real pairs’ scores up and noise pairs’ down;\nwords that share neighbours end up with similar vectors", ha="center", va="center", fontsize=9.5)
a2.set_xlim(-0.6, 8.0); a2.set_ylim(-4.1, 4.7)

# (c) analogy parallelogram
a3.text(2.0, 4.3, "Relations become directions", ha="center", fontsize=11, fontweight="bold")
P = {"man": (0.3, -1.6), "woman": (1.6, 0.5), "king": (2.6, -1.0), "queen": (3.9, 1.1)}
for w, (x, y) in P.items():
    a3.plot(x, y, "o", color=BLUE if w in ("man", "king") else PINK, ms=8); a3.text(x + 0.12, y - 0.42, w, fontsize=10.5)
arr(a3, P["man"], P["woman"], col=ORANGE, lw=2); arr(a3, P["king"], P["queen"], col=ORANGE, lw=2)
arr(a3, P["man"], P["king"], col=GREY, lw=1.4, ls="--"); arr(a3, P["woman"], P["queen"], col=GREY, lw=1.4, ls="--")
a3.text(0.25, 0.0, "woman − man", fontsize=9, color=ORANGE, rotation=58, ha="center", va="center")
a3.text(2.0, -3.0, "king − man + woman ≈ queen", ha="center", fontsize=10.5)
a3.set_xlim(-0.8, 4.8); a3.set_ylim(-4.1, 4.7)
fig.tight_layout(); save(fig, "d11-embed")

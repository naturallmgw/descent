from style import *
# Lesson X3 figure: why word order matters for sentiment; a fair comparison of two models on the same data.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw={"width_ratios": [1, 1.1]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 12); a.set_ylim(0, 10)

def box(a, x, y, w, h, color, text="", alpha=0.18, fs=9.5, weight="normal"):
    for fc, al in [(color, alpha), ("none", 1)]:
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15", fc=fc, ec=color, alpha=al, lw=1.2))
    if text:
        a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight)

def arrow(a, p, q, color=GREY, ls="-"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.4, ls=ls))

# ---- left: same words, opposite meaning
a = axes[0]
a.set_title("Same words, opposite meaning", fontsize=11.5)
box(a, 0.2, 8.3, 5.5, 1.0, TEAL, "it leaked but the tent is sturdy", fs=10.5)
box(a, 6.3, 8.3, 5.5, 1.0, PINK, "the tent is sturdy but it leaked", fs=10.5)
a.text(2.95, 7.85, "positive: what comes after \"but\" decides", ha="center", fontsize=9, color=INK)
a.text(9.05, 7.85, "negative", ha="center", fontsize=9, color=INK)

a.text(0.2, 6.9, "Bag of words: count each word, forget the order", fontsize=10, weight="bold", color=INK)
words = ["it", "leaked", "but", "the", "tent", "is", "sturdy"]
for k, w in enumerate(words):
    box(a, 0.2 + k * 1.66, 5.75, 1.5, 0.75, GREY, f"{w}  1", alpha=0.15, fs=9.5)
a.text(0.2, 5.25, "identical for both reviews, so the model must give them the same score", fontsize=9, color=INK)

a.text(0.2, 4.45, "Adding pairs of neighbouring words helps a little", fontsize=10, weight="bold", color=INK)
a.text(0.2, 3.85, "shared:  it leaked,  the tent,  tent is,  is sturdy", fontsize=9.2, color=INK)
a.text(0.2, 3.3, "only in the first:  leaked but,  but the", fontsize=9.2, color=TEAL)
a.text(6.3, 3.3, "only in the second:  sturdy but,  but it", fontsize=9.2, color=PINK)

a.text(0.2, 2.35, "A transformer reads the whole sequence", fontsize=10, weight="bold", color=INK)
a.text(0.2, 1.3, "Attention lets each word look at the others, and position embeddings\n"
                 "keep the order, so \"but\" can mark which half carries the verdict.\n"
                 "It still has to learn that from examples.", fontsize=9.2, color=INK, va="center")

# ---- right: compare with the same data
a = axes[1]
a.set_title("Compare models on the same data, then count the cost", fontsize=11.5)
box(a, 0.2, 7.6, 3.4, 1.6, BLUE, "large public review set\n(another shop,\nthousands of reviews)", fs=9.2)
box(a, 0.2, 3.9, 3.4, 1.6, ORANGE, "our labelled reviews\n(a thousand or so,\nour products, our slang)", fs=9.2)
box(a, 0.2, 0.6, 3.4, 1.3, GREY, "our test reviews\n(never trained on)", fs=9.2, alpha=0.12)

box(a, 4.6, 7.75, 3.3, 1.3, PURPLE, "transformer,\ntrained once, offline", fs=9.2, alpha=0.22)
box(a, 4.6, 5.55, 3.3, 1.3, PURPLE, "fine-tuned\ntransformer", fs=9.2, alpha=0.38)
box(a, 4.6, 3.05, 3.3, 1.3, TEAL, "bag of words,\nsame data", fs=9.2, alpha=0.3)
arrow(a, (3.65, 8.4), (4.55, 8.4), BLUE)
arrow(a, (6.25, 7.7), (6.25, 6.9), PURPLE)
arrow(a, (3.65, 4.7), (4.55, 6.0), ORANGE)
arrow(a, (3.65, 8.0), (4.55, 3.9), BLUE, ls="--")
arrow(a, (3.65, 4.5), (4.55, 3.6), ORANGE)

box(a, 8.7, 4.1, 3.1, 2.0, GREY, "compare on our test set:\naccuracy with an interval,\nslice by slice,\nand the cost", fs=9.2, alpha=0.12)
arrow(a, (7.95, 6.2), (8.65, 5.5), PURPLE)
arrow(a, (7.95, 3.7), (8.65, 4.6), TEAL)
arrow(a, (3.65, 1.25), (10.25, 1.25), GREY); arrow(a, (10.25, 1.25), (10.25, 4.05), GREY)
a.text(8.7, 7.0, "Is the gain from the model,\nor from the extra data?\nOnly the same data for both\nanswers that.", fontsize=9, color=INK, va="center")
fig.tight_layout()
save(fig, "x3-sentiment")

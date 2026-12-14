from style import *
# Lesson X1 figure: the project workflow; a time-based validation scheme; the learning curve of a baseline-first habit.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

fig, axes = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw={"width_ratios": [1, 1.15]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def box(a, x, y, w, h, color):
    for fc, al in [(color, 0.18), ("none", 1)]:
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.22",
                                   fc=fc, ec=color, alpha=al, lw=1.2))

def arrow(a, p, q, color=GREY):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.5))

# ---- 1: workflow
a = axes[0]
steps = [("Frame", "who asks, when, and what counts as a good answer", BLUE),
         ("Split by time", "lock away the latest sales as the test set", ORANGE),
         ("Explore and clean", "write down every decision", TEAL),
         ("Baselines", "the simple rule any model must beat", PURPLE),
         ("Features and models", "one pipeline; compare by cross-validation", PINK),
         ("Test once", "the locked set, one time, for the chosen model", GOLD),
         ("Error analysis and report", "where it fails, how sure we are, what next", BLUE)]
for i, (head, sub, c) in enumerate(steps):
    y = 8.85 - i * 1.32
    box(a, 0.4, y, 9.2, 0.95, c)
    a.text(0.7, y + 0.62, f"{i + 1}  {head}", fontsize=10.5, weight="bold", color=INK, va="center")
    a.text(0.7, y + 0.27, sub, fontsize=8.8, color=INK, va="center")
    if i < len(steps) - 1:
        arrow(a, (5, y - 0.02), (5, y - 0.34))
a.annotate("", xy=(9.75, 6.4), xytext=(9.75, 0.75), annotation_clip=False,
           arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.3, connectionstyle="arc3,rad=0.3", ls="--"))
a.text(10.75, 3.6, "error analysis\nsends you back", fontsize=8.5, color=GREY, rotation=90, ha="center", va="center")
a.set_title("An end-to-end project", fontsize=11.5)

# ---- 2: time series split
a = axes[1]
x0, x1 = 0.6, 9.6
months = 20
w = (x1 - x0) / months
a.text(x0, 9.3, "sales in date order  →", fontsize=9.5, color=INK)
for k in range(5):
    y = 8.2 - k * 1.05
    n_train = 5 + 2.5 * k
    a.add_patch(Rectangle((x0, y), n_train * w, 0.6, fc=BLUE, alpha=0.75, ec="white"))
    a.add_patch(Rectangle((x0 + n_train * w, y), 2.5 * w, 0.6, fc=ORANGE, alpha=0.85, ec="white"))
    a.text(x0 - 0.15, y + 0.3, f"fold {k + 1}", ha="right", va="center", fontsize=9, color=INK)
test_x = x0 + 17.5 * w
y = 8.2 - 5 * 1.05 - 0.3
a.add_patch(Rectangle((x0, y), 17.5 * w, 0.6, fc=BLUE, alpha=0.45, ec="white"))
a.text(x0 + 8.75 * w, y + 0.3, "refit the chosen model on everything before the cut-off", ha="center", va="center", fontsize=8.5, color=INK)
a.add_patch(Rectangle((test_x, y), 2.5 * w, 0.6, fc=PINK, alpha=0.85, ec="white"))
a.text(x0 - 0.15, y + 0.3, "final", ha="right", va="center", fontsize=9, color=INK)
a.plot([test_x, test_x], [y - 0.3, 9.0], color=PINK, ls="--", lw=1.2)
a.text(test_x - 0.1, y - 0.6, "cut-off date", ha="center", fontsize=8.5, color=PINK)
for (c, lab, xx) in [(BLUE, "train", 1.0), (ORANGE, "validate", 3.0), (PINK, "test, used once", 5.4)]:
    a.add_patch(Rectangle((xx, 1.0), 0.4, 0.35, fc=c, alpha=0.8))
    a.text(xx + 0.55, 1.17, lab, va="center", fontsize=9, color=INK)
a.text(x0, 0.3, "Every validation block lies after its training data, as real predictions will.", fontsize=9, color=INK)
a.set_title("Time-series cross-validation, then one look at the test set", fontsize=11.5)

save(fig, "x1-project")

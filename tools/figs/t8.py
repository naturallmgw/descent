from style import *
# Lesson T8 figure: the EDA checklist; a confounder; the leakage timeline.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 3, figsize=(19, 6), gridspec_kw={"width_ratios": [1.05, 1, 1.25]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def box(a, x, y, w, h, text, color, size=9.5, bold=False):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.25",
                               fc=color, ec=color, alpha=0.18, lw=1.2))
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.25", fc="none", ec=color, lw=1.2))
    a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
           weight="bold" if bold else "normal")

def arrow(a, p, q, color=GREY, ls="-", lw=1.6):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, color=color, lw=lw, linestyle=ls))

# ---- 1: checklist
a = axes[0]
steps = [("1  Look", "shape, types, a few rows, what each column means", BLUE),
         ("2  Check", "duplicates, impossible values, where data is missing", ORANGE),
         ("3  One at a time", "distributions, skew, outliers, rare categories", TEAL),
         ("4  Against the target", "rates or means per group, with intervals", PURPLE),
         ("5  Two at once", "interactions, small groups, Simpson's paradox", PINK),
         ("6  Question it", "confounders, leaks, how the data was collected", GOLD)]
for i, (head, sub, c) in enumerate(steps):
    y = 8.7 - i * 1.55
    box(a, 0.4, y, 9.2, 1.1, "", c)
    a.text(0.75, y + 0.72, head, fontsize=10.5, weight="bold", color=INK, va="center")
    a.text(0.75, y + 0.3, sub, fontsize=8.8, color=INK, va="center")
    if i < len(steps) - 1:
        arrow(a, (5, y - 0.02), (5, y - 0.38))
a.set_title("An EDA checklist: each step can send you back", fontsize=11.5)

# ---- 2: confounder
a = axes[1]
box(a, 3.2, 7.6, 3.6, 1.3, "class", BLUE, size=11, bold=True)
box(a, 0.3, 2.4, 3.4, 1.3, "port of\nboarding", PURPLE, size=10.5, bold=True)
box(a, 6.3, 2.4, 3.4, 1.3, "survival", TEAL, size=11, bold=True)
arrow(a, (4.3, 7.5), (2.3, 3.85), BLUE, lw=2)
arrow(a, (5.7, 7.5), (7.7, 3.85), BLUE, lw=2)
arrow(a, (3.85, 3.05), (6.15, 3.05), GREY, ls="--", lw=1.6)
a.text(5, 3.5, "?", fontsize=16, color=INK, ha="center", weight="bold")
a.text(1.2, 5.9, "1st-class passengers\nboarded mostly at Carrow", fontsize=8.8, color=INK, ha="center")
a.text(8.8, 5.9, "1st-class passengers\nsurvived more often", fontsize=8.8, color=INK, ha="center")
a.text(5, 1.3, "Port and survival move together because both\ndepend on class. Compare within each class.",
       fontsize=9, color=INK, ha="center")
a.set_title("A confounder: a common cause of both", fontsize=11.5)

# ---- 3: leakage timeline
a = axes[2]
a.plot([0.5, 9.6], [5, 5], color=INK, lw=1.5)
for x, lab in [(1.2, "booking"), (3.0, "boarding"), (6.2, "the sinking"), (8.6, "records\nafterwards")]:
    a.plot([x, x], [4.8, 5.2], color=INK, lw=1.5)
    a.text(x, 4.35, lab, ha="center", va="top", fontsize=9, color=INK)
a.plot([4.6, 4.6], [1.2, 9.2], color=ORANGE, lw=2, ls="--")
a.text(4.6, 9.45, "the moment of prediction", ha="center", fontsize=9.5, color=ORANGE, weight="bold")
box(a, 0.4, 6.0, 3.9, 2.6, "known before:\nclass, sex, age,\nfare, family, port", TEAL, size=9.3)
box(a, 5.0, 6.0, 4.6, 2.6, "known only after:\nlifeboat number,\nbody number", PINK, size=9.3)
a.text(2.35, 2.6, "usable features", ha="center", fontsize=10, color=TEAL, weight="bold")
a.text(7.3, 2.6, "leaks: they encode\nthe answer", ha="center", fontsize=10, color=PINK, weight="bold")
a.set_title("Target leakage: information from after the outcome", fontsize=11.5)

fig.tight_layout(w_pad=2)
save(fig, "t8-eda")

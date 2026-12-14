from style import *
# Lesson T6 figure: wide and long tables; which rows each join keeps; merge_asof on a timeline.
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0, 1.15]})
for a in axes[:2]:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def cell(a, x, y, w, h, text, color, alpha=0.18, size=8.6):
    a.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=alpha, edgecolor=color, lw=1))
    a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, family="monospace")

# ---- 1: wide <-> long
a = axes[0]
h = 0.62
wide = [["student", "term1", "term2"], ["Asha", "72", "78"], ["Bilal", "58", "61"]]
for i, row in enumerate(wide):
    for j, v in enumerate(row):
        colr = GREY if i == 0 else (ORANGE if j == 0 else BLUE)
        cell(a, 0.1 + j * 1.15, 7.2 - i * h, 1.15, h, v, colr)
a.text(1.85, 8.25, "wide: one column per term", ha="center", fontsize=9.5, color=INK, weight="bold")
long = [["student", "term", "score"], ["Asha", "term1", "72"], ["Bilal", "term1", "58"],
        ["Asha", "term2", "78"], ["Bilal", "term2", "61"]]
for i, row in enumerate(long):
    for j, v in enumerate(row):
        colr = GREY if i == 0 else [ORANGE, PURPLE, BLUE][j]
        cell(a, 6.0 + j * 1.3, 8.0 - i * h, 1.3, h, v, colr)
a.text(7.95, 9.05, "long (tidy): one row per student per term", ha="center", fontsize=9.5, color=INK, weight="bold")
a.add_patch(FancyArrowPatch((3.75, 6.9), (5.85, 6.9), arrowstyle="-|>", mutation_scale=16, color=TEAL, lw=1.8))
a.text(4.8, 7.15, "melt", ha="center", fontsize=9.5, color=TEAL, family="monospace")
a.add_patch(FancyArrowPatch((5.85, 6.2), (3.75, 6.2), arrowstyle="-|>", mutation_scale=16, color=PINK, lw=1.8))
a.text(4.8, 5.75, "pivot", ha="center", fontsize=9.5, color=PINK, family="monospace")
a.text(0.1, 4.4, "Tidy data:\n  every column is one variable\n  every row is one observation\n  every table is one kind of thing",
       fontsize=9.2, color=INK, va="top", linespacing=1.5)
a.text(0.1, 1.6, "wide.melt(id_vars='student', var_name='term', value_name='score')",
       fontsize=8.4, color=GREY, family="monospace")
a.set_title("reshaping: the same data, two shapes", fontsize=11)

# ---- 2: joins as key sets
a = axes[1]
a.add_patch(Circle((3.7, 5.9), 2.5, facecolor=BLUE, alpha=0.16, edgecolor=BLUE, lw=1.5))
a.add_patch(Circle((6.3, 5.9), 2.5, facecolor=ORANGE, alpha=0.16, edgecolor=ORANGE, lw=1.5))
a.text(3.7, 8.75, "orders", ha="center", fontsize=9.5, color=BLUE, weight="bold")
a.text(6.3, 8.75, "customers", ha="center", fontsize=9.5, color=ORANGE, weight="bold")
a.text(2.35, 5.9, "cust 5", ha="center", va="center", fontsize=9.2, color=INK, family="monospace")
a.text(5.0, 5.9, "cust\n1, 2, 3", ha="center", va="center", fontsize=9.2, color=INK, family="monospace")
a.text(7.65, 5.9, "cust 4", ha="center", va="center", fontsize=9.2, color=INK, family="monospace")
a.text(2.35, 4.9, "left_only", ha="center", fontsize=8, color=GREY, family="monospace")
a.text(5.0, 4.6, "both", ha="center", fontsize=8, color=GREY, family="monospace")
a.text(7.65, 4.9, "right_only", ha="center", fontsize=8, color=GREY, family="monospace")
rows = [("how='inner'", "both", TEAL), ("how='left'", "both + left_only", BLUE),
        ("how='right'", "both + right_only", ORANGE), ("how='outer'", "all three", PURPLE)]
for i, (k, v, c) in enumerate(rows):
    a.text(1.0, 2.55 - i * 0.62, k, fontsize=9, color=c, family="monospace", weight="bold")
    a.text(4.3, 2.55 - i * 0.62, v, fontsize=9, color=INK)
a.set_title("merge: which keys survive each join", fontsize=11)

# ---- 3: merge_asof
a = axes[2]
for s in ["top", "right"]:
    a.spines[s].set_visible(False)
steps = [(1, 20), (46, 25), (80, 30), (92, None)]
for (x0, p), (x1, _) in zip(steps[:-1], steps[1:]):
    a.plot([x0, x1], [p, p], color=GREY, lw=2.5)
    a.text(min(x0, 66), p + 0.7, f"price {p} from day {x0}", fontsize=8.6, color=GREY)
sales = [(10, 20), (38, 20), (46, 25), (91, 30)]
for x, p in sales:
    a.plot([x, x], [15, p], color=TEAL, lw=1, ls=":")
    a.scatter([x], [15], color=TEAL, s=40, zorder=3)
    a.scatter([x], [p], color=PINK, s=40, zorder=3)
a.text(1, 15.9, "sales", fontsize=8.8, color=TEAL)
a.set_xlim(-2, 95); a.set_ylim(13.5, 33)
a.grid(color=GREY, alpha=0.2, lw=0.6)
a.set_xlabel("day of the year"); a.set_ylabel("price")
a.text(50, 17.2, "each sale takes the last price\nstarting on or before its date",
       fontsize=8.8, color=PINK, ha="left")
a.set_title("merge_asof: match on the nearest earlier time", fontsize=11)

fig.tight_layout(w_pad=2.5)
save(fig, "t6-wrangling")

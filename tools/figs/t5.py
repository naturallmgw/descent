from style import *
# Lesson T5 figure: anatomy of a DataFrame; alignment by label; split-apply-combine.
from matplotlib.patches import Rectangle

fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), gridspec_kw={"width_ratios": [1.25, 0.9, 1.25]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def cell(a, x, y, w, h, text, color, alpha=0.22, size=8.6, mono=True, txt=INK):
    a.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=alpha, edgecolor=color, lw=1))
    a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=txt,
           family="monospace" if mono else "DejaVu Sans")

# ---- 1: anatomy
a = axes[0]
rows = ["Dhaka", "Khulna", "Sylhet", "Barishal"]
cols = [("population", "float64", ["10.3", "0.7", "0.5", "0.4"], BLUE),
        ("coastal", "bool", ["False", "True", "False", "True"], TEAL),
        ("founded", "int64", ["1608", "1884", "1878", "1876"], PURPLE)]
x0, y0, w, h = 2.4, 6.2, 2.25, 0.72
a.text(1.25, y0 + h + 0.25, "index", ha="center", fontsize=9, color=ORANGE, weight="bold")
for i, r in enumerate(rows):
    cell(a, 0.15, y0 - i * h, 2.2, h, r, ORANGE)
for j, (name, dt, vals, colr) in enumerate(cols):
    cell(a, x0 + j * w, y0 + h, w, h, name, GREY, alpha=0.18, size=8.8)
    for i, v in enumerate(vals):
        cell(a, x0 + j * w, y0 - i * h, w, h, v, colr, alpha=0.16)
    a.text(x0 + j * w + w / 2, y0 - 4 * h + 0.35, dt, ha="center", fontsize=8.6, color=colr, family="monospace")
a.text(x0 + 1.5 * w, y0 + 2 * h + 0.25, "columns", ha="center", fontsize=9, color=GREY, weight="bold")
a.add_patch(Rectangle((x0 + 2 * w - 0.05, y0 - 3 * h - 0.05), w + 0.1, 5 * h + 0.1, fill=False, edgecolor=PINK, lw=2))
a.text(x0 + 2.5 * w, 2.35, "df['founded']\na Series:\nvalues + the same index", ha="center", fontsize=8.8, color=PINK)
a.text(0.2, 1.0, "df.loc['Khulna', 'founded']  → 1884   (labels)\ndf.iloc[1, 2]                → 1884   (positions)",
       fontsize=8.8, family="monospace", color=INK)
a.set_title("a DataFrame: columns of one dtype each, sharing an index", fontsize=11)

# ---- 2: alignment
a = axes[1]
s1 = [("Dhaka", "350"), ("Sylhet", "280"), ("Rajshahi", "120")]
s2 = [("Sylhet", "820"), ("Dhaka", "330"), ("Khulna", "290")]
res = [("Dhaka", "680"), ("Khulna", "NaN"), ("Rajshahi", "NaN"), ("Sylhet", "1100")]
def series(x, y, items, colr, title):
    a.text(x + 1.4, y + 1.05, title, ha="center", fontsize=9, color=INK, family="monospace")
    for i, (k, v) in enumerate(items):
        cell(a, x, y - i * 0.62, 1.55, 0.62, k, ORANGE, size=8.2)
        cell(a, x + 1.55, y - i * 0.62, 1.2, 0.62, v, colr, size=8.2,
             txt=PINK if v == "NaN" else INK)
series(0.1, 8.3, s1, BLUE, "rain")
series(5.6, 8.3, s2, TEAL, "june")
a.text(4.15, 7.95, "+", fontsize=18, ha="center", color=INK)
series(2.9, 4.6, res, PURPLE, "rain + june")
a.text(5.0, 1.2, "values are matched by label, not by position;\na label in only one Series gives NaN",
       ha="center", fontsize=9, color=GREY)
a.set_title("arithmetic lines up the labels", fontsize=11)

# ---- 3: split-apply-combine
a = axes[2]
data = [("North", 30), ("South", 45), ("North", 25), ("East", 20), ("South", 35), ("North", 40), ("East", 15), ("South", 50)]
colours = {"North": BLUE, "South": ORANGE, "East": TEAL}
for i, (b, c) in enumerate(data):
    cell(a, 0.1, 8.6 - i * 0.62, 1.5, 0.62, b, colours[b], size=8)
    cell(a, 1.6, 8.6 - i * 0.62, 0.9, 0.62, str(c), colours[b], size=8)
a.text(1.3, 9.45, "orders", ha="center", fontsize=9, family="monospace")
groups = {"East": [20, 15], "North": [30, 25, 40], "South": [45, 35, 50]}
y = 8.9
for g, vals in groups.items():
    for k, v in enumerate(vals):
        cell(a, 3.8, y - k * 0.55, 1.4, 0.55, g, colours[g], size=7.8)
        cell(a, 5.2, y - k * 0.55, 0.8, 0.55, str(v), colours[g], size=7.8)
    cell(a, 7.6, y - 0.55, 1.4, 0.55, g, colours[g], size=8, alpha=0.3)
    cell(a, 9.0, y - 0.55, 0.8, 0.55, str(sum(vals)), colours[g], size=8, alpha=0.3)
    a.annotate("", xy=(7.5, y - 0.28), xytext=(6.1, y - 0.28 - 0.2 * (len(vals) - 2)),
               arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.1))
    y -= len(vals) * 0.55 + 0.6
a.text(3.15, 6.4, "→", fontsize=16, ha="center", color=GREY)
a.text(4.9, 9.65, "1 split by branch", ha="center", fontsize=9, color=INK)
a.text(6.75, 9.3, "2 apply sum", ha="center", fontsize=9, color=INK)
a.text(8.7, 9.65, "3 combine", ha="center", fontsize=9, color=INK)
a.text(5.1, 1.0, "orders.groupby('branch')['cups'].sum()", ha="center", fontsize=9.2, family="monospace", color=INK)
a.set_title("groupby: split, apply, combine", fontsize=11)

fig.tight_layout()
save(fig, "t5-dataframe")

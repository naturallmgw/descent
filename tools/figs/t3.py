from style import *
# Lesson T3 figure: broadcasting a row against a matrix; a column plus a row; the compatibility rule.
from matplotlib.patches import Rectangle

fig, axes = plt.subplots(1, 3, figsize=(18, 5.0), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0.8, 9.6)

def note(a, x, y, text, color=INK, size=8.8, ha="center", family="DejaVu Sans"):
    a.text(x, y, text, fontsize=size, ha=ha, va="center", color=color, family=family)

def grid(a, x0, y0, vals, color, ghost=None, s=0.62, size=8):
    rows, cols = len(vals), len(vals[0])
    for i in range(rows):
        for j in range(cols):
            g = ghost is not None and ghost(i, j)
            a.add_patch(Rectangle((x0 + s * j, y0 - s * i), s, s, facecolor=color, alpha=0.06 if g else 0.25,
                                  edgecolor=color, lw=1.0, linestyle=(0, (2, 2)) if g else "-"))
            a.text(x0 + s * j + s / 2, y0 - s * i + s / 2, str(vals[i][j]), fontsize=size, ha="center", va="center",
                   color=GREY if g else INK, family="monospace")

m = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
row = [10, 20, 30, 40]

# ---- 1: (3, 4) + (4,)
a = axes[0]
grid(a, 0.2, 6.6, m, BLUE)
note(a, 1.44, 7.75, "m  (3, 4)", INK, 9.5, family="monospace")
note(a, 2.95, 6.0, "+", INK, 16)
grid(a, 3.3, 6.6, [row, row, row], ORANGE, ghost=lambda i, j: i > 0)
note(a, 4.54, 7.75, "row  (4,) → (1, 4) → (3, 4)", INK, 9, family="monospace")
note(a, 6.05, 6.0, "=", INK, 16)
grid(a, 6.4, 6.6, [[m[i][j] + row[j] for j in range(4)] for i in range(3)], TEAL)
note(a, 7.64, 7.75, "(3, 4)", INK, 9.5, family="monospace")
note(a, 0.9, 3.6, "  m: (3, 4)\nrow:    (4,)   padded on the left to (1, 4)\n     ------\n     (3, 4)   the 1 is stretched to 3",
     INK, 9, ha="left", family="monospace")
note(a, 5.0, 1.6, "dashed cells are not stored: the same row is read again\n(a stride of 0 on the stretched axis)", GREY, 9)
a.set_title("a matrix plus a row: one number per column", fontsize=10.5)

# ---- 2: (3, 1) + (1, 4)
a = axes[1]
col = [[100], [200], [300]]
grid(a, 0.3, 6.6, [[100] * 4, [200] * 4, [300] * 4], PURPLE, ghost=lambda i, j: j > 0)
note(a, 1.54, 7.75, "col (3, 1)", INK, 9.5, family="monospace")
note(a, 3.05, 6.0, "+", INK, 16)
grid(a, 3.4, 6.6, [[1, 2, 3, 4]] * 3, ORANGE, ghost=lambda i, j: i > 0)
note(a, 4.64, 7.75, "row (1, 4)", INK, 9.5, family="monospace")
note(a, 6.15, 6.0, "=", INK, 16)
grid(a, 6.5, 6.6, [[c + r for r in [1, 2, 3, 4]] for c in [100, 200, 300]], TEAL, size=7.5)
note(a, 7.74, 7.75, "(3, 4)", INK, 9.5, family="monospace")
note(a, 5.0, 3.5, "both are stretched: every pair (i, j) appears once\nD[i, j] = col[i] + row[j]", INK, 9.5)
note(a, 5.0, 1.9, "a[:, None] + b[None, :]   →   all pairs\n(distances, comparisons, one-hot labels, ...)", GREY, 9, family="monospace")
a.set_title("a column plus a row: every combination", fontsize=10.5)

# ---- 3: the rule
a = axes[2]
note(a, 5.0, 9.0, "line the shapes up on the right;\neach pair must be equal or contain a 1", INK, 9.5)
cases = [("(3, 4)", "(4,)", "(3, 4)", TEAL), ("(3, 1)", "(1, 4)", "(3, 4)", TEAL),
         ("(8, 1, 6, 1)", "(7, 1, 5)", "(8, 7, 6, 5)", TEAL), ("(3, 4)", "(3,)", "4 ≠ 3: error", PINK),
         ("(2, 3)", "(3, 2)", "3 ≠ 2: error", PINK)]
for k, (s1, s2, res, colr) in enumerate(cases):
    y = 7.4 - 1.35 * k
    note(a, 4.0, y + 0.25, f"{s1:>12}", INK, 9, ha="right", family="monospace")
    note(a, 4.0, y - 0.25, f"{s2:>12}", INK, 9, ha="right", family="monospace")
    note(a, 4.6, y, "→", GREY, 12)
    note(a, 5.2, y, res, colr, 9.5, ha="left", family="monospace")
a.set_title("the rule", fontsize=10.5)

fig.tight_layout()
save(fig, "t3-broadcast")

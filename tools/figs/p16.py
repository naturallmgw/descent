from style import *
# Lesson P16 figure: from source text to bytecode; the value stack running it; a list of ints in memory vs a NumPy array.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), gridspec_kw={"width_ratios": [1.0, 1.3, 1.1]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def box(a, x, y, w, h, text, color, size=8.8, alpha=0.15, weight="normal", family=None):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                               facecolor=color, alpha=alpha, edgecolor=color, lw=1.3))
    a.text(x, y, text, fontsize=size, ha="center", va="center", color=INK, weight=weight, family=family)

def arrow(a, p, q, rad=0.0, color=GREY):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.4,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=3, shrinkB=3))

# ---- 1: from text to a code object
a = axes[0]
box(a, 5, 9.35, 8.6, 0.8, "total = price * (1 + tax)", GREY, size=9.6, family="monospace")
a.text(0.2, 8.55, "tokenizer", fontsize=8.3, color=INK, style="italic")
arrow(a, (5, 8.93), (5, 8.27))
toks = ["total", "=", "price", "*", "(", "1", "+", "tax", ")"]
x = 0.35
for t in toks:
    w = 0.32 + 0.2 * len(t)
    box(a, x + w / 2, 7.85, w, 0.62, t, BLUE, size=8.4, family="monospace")
    x += w + 0.12
a.text(0.2, 7.15, "parser", fontsize=8.3, color=INK, style="italic")
arrow(a, (5, 7.5), (5, 6.75))
# a small syntax tree
nodes = {"Assign": (5.0, 6.4), "total": (3.1, 5.35), "*": (6.6, 5.35), "price": (5.4, 4.3),
         "+": (7.8, 4.3), "1": (7.0, 3.25), "tax": (8.7, 3.25)}
edges = [("Assign", "total"), ("Assign", "*"), ("*", "price"), ("*", "+"), ("+", "1"), ("+", "tax")]
for p, q in edges:
    a.plot([nodes[p][0], nodes[q][0]], [nodes[p][1], nodes[q][1]], color=GREY, lw=1.1, zorder=0)
for name, (nx, ny) in nodes.items():
    color = ORANGE if name in ("Assign", "*", "+") else TEAL
    box(a, nx, ny, max(0.8, 0.32 + 0.2 * len(name)), 0.6, name, color, size=8.4, alpha=0.2, family="monospace")
a.text(0.2, 2.65, "compiler", fontsize=8.3, color=INK, style="italic")
arrow(a, (5, 2.95), (5, 2.35))
code = ["LOAD_NAME   price", "LOAD_CONST  1", "LOAD_NAME   tax", "BINARY_OP   +",
        "BINARY_OP   *", "STORE_NAME  total"]
for i, line in enumerate(code):
    col, row = i // 3, i % 3
    a.text(0.8 + col * 4.6, 1.9 - row * 0.55, line, fontsize=8.4, family="monospace", color=PURPLE, va="center")
a.set_title("source text to bytecode", fontsize=10.5)

# ---- 2: the value stack
a = axes[1]
steps = [("LOAD_NAME\nprice", ["10"]), ("LOAD_CONST\n1", ["10", "1"]), ("LOAD_NAME\ntax", ["10", "1", "0.25"]),
         ("BINARY_OP\n+", ["10", "1.25"]), ("BINARY_OP\n*", ["12.5"]), ("STORE_NAME\ntotal", [])]
w = 1.45
for i, (label, stack) in enumerate(steps):
    cx = 0.95 + i * 1.62
    a.text(cx, 7.3, label, fontsize=7.6, ha="center", va="center", family="monospace", color=PURPLE)
    a.plot([cx - w / 2, cx + w / 2], [2.6, 2.6], color=INK, lw=1.2)
    for j, v in enumerate(stack):
        color = ORANGE if (i in (3, 4) and j == len(stack) - 1) else BLUE
        box(a, cx, 3.05 + j * 0.92, w - 0.1, 0.8, v, color, size=9.0, family="monospace")
arrow(a, (0.4, 6.5), (9.6, 6.5))
a.text(5.0, 6.15, "one instruction after another, left to right", fontsize=8.2, ha="center", color=GREY)
a.text(5.0, 1.85, "each instruction pops its inputs from the top and pushes its result",
       fontsize=8.6, ha="center", color=INK)
a.text(5.0, 1.2, "after the last one, total = 12.5 is stored in the namespace", fontsize=8.6, ha="center", color=INK)
a.set_title("the evaluation loop runs it on a value stack", fontsize=10.5)

# ---- 3: memory
a = axes[2]
a.text(0.2, 9.3, "Python list [3, 1, 4]", fontsize=9.2, weight="bold", color=INK)
box(a, 1.55, 8.15, 2.5, 1.1, "list object\nrefcount, type,\nsize, items", BLUE, size=8.0)
for i in range(3):
    a.add_patch(Rectangle((3.4 + i * 0.75, 7.85), 0.7, 0.6, facecolor=BLUE, alpha=0.12, edgecolor=BLUE))
    a.text(3.75 + i * 0.75, 8.15, "ptr", fontsize=7.5, ha="center", va="center", color=INK)
arrow(a, (2.8, 8.15), (3.4, 8.15))
for i, v in enumerate([3, 1, 4]):
    ox = 1.6 + i * 3.0
    box(a, ox, 5.95, 2.6, 1.25, f"int object\nrefcount · type ·\nsize · digit {v}", ORANGE, size=7.9)
    arrow(a, (3.75 + i * 0.75, 7.8), (ox, 6.62), rad=0.0)
a.text(5.0, 4.75, "each element is a pointer to a separate object,\nwhose type is checked every time it is used",
       fontsize=8.0, ha="center", va="center", color=INK)

a.text(0.2, 3.85, "NumPy array([3, 1, 4], dtype=int64)", fontsize=9.2, weight="bold", color=INK)
box(a, 1.55, 2.7, 2.5, 1.1, "array object\ndtype int64,\nshape, strides", TEAL, size=8.0)
for i, v in enumerate([3, 1, 4]):
    a.add_patch(Rectangle((3.4 + i * 1.6, 2.35), 1.55, 0.7, facecolor=TEAL, alpha=0.2, edgecolor=TEAL))
    a.text(4.175 + i * 1.6, 2.7, str(v), fontsize=9, ha="center", va="center", color=INK, family="monospace")
arrow(a, (2.8, 2.7), (3.4, 2.7))
a.text(5.0, 1.55, "one block of raw 8-byte numbers, one type for all:", fontsize=8.0, ha="center", color=INK)
a.text(5.0, 1.0, "a single loop in C runs over them", fontsize=8.0, ha="center", color=INK)
a.set_title("objects in memory", fontsize=10.5)

save(fig, "p16-cpython")

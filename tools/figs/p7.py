from style import *
# Lesson P7 figure: the parts of a function, and the LEGB scopes a name is looked up in.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1.5, 1]})
for a in axes: a.axis("off")

a = axes[0]; a.set_xlim(0, 24.5); a.set_ylim(-0.5, 10)
code = [
    ("def price(amount, tax_rate=0.15, *, discount=0.0):", "name, parameters, a default,\nand * makes discount keyword-only", BLUE),
    ('    """Price after discount and tax."""', "docstring: what help() shows", TEAL),
    ("    net = amount * (1 - discount)", "a local name: it exists only\nwhile this call runs", PURPLE),
    ("    return round(net * (1 + tax_rate), 2)", "return ends the call and\nsends one value back", ORANGE),
    ("", "", None),
    ("total = price(1000, discount=0.1)", "a call: 1000 is bound to amount,\n0.1 to discount, tax_rate keeps 0.15", PINK),
]
for i, (line, note, color) in enumerate(code):
    y = 8.6 - i * 1.55
    if not line:
        continue
    a.add_patch(FancyBboxPatch((0.1, y - 0.45), 14.8, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                               facecolor=color, alpha=0.12, edgecolor="none"))
    a.text(0.3, y, line, fontsize=8.6, family="monospace", color=INK, va="center")
    a.add_patch(FancyArrowPatch((15.1, y), (15.9, y), arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1))
    a.text(16.1, y, note, fontsize=9, color=color, va="center")
a.text(0.3, -0.1, "total == 1035.0", fontsize=9.6, family="monospace", color=INK)
a.set_title("the parts of a function", fontsize=10.5)

a = axes[1]; a.set_xlim(0, 10); a.set_ylim(0, 10)
layers = [
    (0.2, 0.4, 9.6, 9.0, "B  builtins: len, print, sum, range …", GREY),
    (0.8, 0.9, 8.4, 7.3, "G  global: the file's top-level names (x, price)", BLUE),
    (1.4, 1.4, 7.2, 5.6, "E  enclosing: an outer function's (count)", PURPLE),
    (2.0, 1.9, 6.0, 3.9, "L  local: this call's names (n)", ORANGE),
]
for x, y, w, h, label, color in layers:
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                               facecolor=color, alpha=0.10, edgecolor=color, lw=1.4))
    a.text(x + 0.25, y + h - 0.45, label, fontsize=8.8, color=color, fontweight="bold", va="center")
a.text(5.0, 3.9, "print(n, count, x, len)", fontsize=9.5, family="monospace", ha="center", color=INK)
a.text(5.0, 2.75, "each name is looked up L → E → G → B;\nthe first scope that has it wins",
       fontsize=8.8, ha="center", color=INK, va="center")
a.set_title("where Python looks for a name: LEGB", fontsize=10.5)
save(fig, "p7-functions")

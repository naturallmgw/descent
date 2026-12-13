from style import *
# Lesson P8 figure: a comprehension is a loop folded into one expression; a generator makes values on request.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1.15, 1]})
for a in axes: a.axis("off")

CW = 0.226   # width of one monospace character in data units at fontsize 11

def code(a, x, y, parts, size=11):
    """Write coloured pieces of code one after another, with a soft box behind the coloured ones."""
    for text, color in parts:
        if color is not None:
            a.add_patch(FancyBboxPatch((x - 0.04, y - 0.33), len(text) * CW + 0.08, 0.66,
                                       boxstyle="round,pad=0.02,rounding_size=0.1",
                                       facecolor=color, alpha=0.16, edgecolor="none"))
        a.text(x, y, text, fontsize=size, family="monospace", color=INK, va="center")
        x += len(text) * CW
    return x

a = axes[0]; a.set_xlim(0, 13.5); a.set_ylim(0, 10)
a.text(0.2, 9.3, "a loop that builds a list", fontsize=9.5, color=INK, fontweight="bold")
code(a, 0.4, 8.4, [("result = []", None)])
code(a, 0.4, 7.6, [("for n in numbers:", BLUE)])
code(a, 0.4, 6.8, [("    ", None), ("if n > 0:", PURPLE)])
code(a, 0.4, 6.0, [("        result.append(", None), ("n * n", ORANGE), (")", None)])

a.text(0.2, 4.6, "the same list as one comprehension", fontsize=9.5, color=INK, fontweight="bold")
code(a, 0.4, 3.7, [("result = [", None), ("n * n", ORANGE), (" ", None), ("for n in numbers", BLUE),
                   (" ", None), ("if n > 0", PURPLE), ("]", None)])
x0 = 0.4 + 10 * CW
centres = [x0 + 2.5 * CW, x0 + 6 * CW + 8 * CW, x0 + 23 * CW + 4 * CW]
notes = [(centres[0], 2.25, "1. what each item becomes", ORANGE), (centres[1], 1.6, "2. where the items come from", BLUE),
         (centres[2], 2.25, "3. which items to keep", PURPLE)]
for x, y, text, color in notes:
    a.add_patch(FancyArrowPatch((x, y + 0.3), (x, 3.25), arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1))
    a.text(x, y, text, fontsize=9, color=color, ha="center", va="center")
a.text(0.2, 0.45, "Read it as: n squared, for each n in numbers, if n is positive.\n"
                 "Round brackets instead of square ones give a generator; {k: v for …} gives a dict.",
       fontsize=9, color=INK, va="center")
a.set_title("a comprehension is a loop written as one expression", fontsize=10.5)

a = axes[1]; a.set_xlim(0, 10); a.set_ylim(0, 10)
a.text(0.2, 9.3, "[n * n for n in range(1_000_000)]", fontsize=10, family="monospace", color=INK)
for i in range(8):
    a.add_patch(FancyBboxPatch((0.3 + i * 0.95, 7.7), 0.8, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                               facecolor=BLUE, alpha=0.35, edgecolor=BLUE, lw=1))
    a.text(0.7 + i * 0.95, 8.1, ["0", "1", "4", "9", "16", "25", "…", "10¹²"][i], fontsize=8, ha="center",
           va="center", color=INK)
a.text(0.3, 7.0, "builds all 1,000,000 values at once and keeps them:\nabout 8 MB before you use the first one",
       fontsize=9, color=BLUE, va="center")

a.text(0.2, 5.2, "(n * n for n in range(1_000_000))", fontsize=10, family="monospace", color=INK)
a.add_patch(FancyBboxPatch((0.3, 3.3), 3.2, 1.2, boxstyle="round,pad=0.02,rounding_size=0.15",
                           facecolor=ORANGE, alpha=0.14, edgecolor=ORANGE, lw=1.3))
a.text(1.9, 3.9, "generator\nremembers only n", fontsize=8.8, ha="center", va="center", color=ORANGE)
a.add_patch(FancyBboxPatch((4.55, 3.55), 0.7, 0.7, boxstyle="round,pad=0.02,rounding_size=0.08",
                           facecolor=ORANGE, alpha=0.35, edgecolor=ORANGE, lw=1))
a.text(4.9, 3.9, "9", fontsize=8.5, ha="center", va="center", color=INK)
a.add_patch(FancyArrowPatch((3.6, 3.9), (4.45, 3.9), arrowstyle="-|>", mutation_scale=9, color=ORANGE, lw=1.1))
a.add_patch(FancyArrowPatch((5.35, 3.9), (6.3, 3.9), arrowstyle="-|>", mutation_scale=9, color=ORANGE, lw=1.1))
a.add_patch(FancyBboxPatch((6.4, 3.3), 2.6, 1.2, boxstyle="round,pad=0.02,rounding_size=0.15",
                           facecolor=TEAL, alpha=0.14, edgecolor=TEAL, lw=1.3))
a.text(7.7, 3.9, "sum( … )\nasks for the next", fontsize=8.8, ha="center", va="center", color=TEAL)
a.text(0.3, 2.2, "makes one value each time it is asked, then forgets it:\nabout 200 bytes, however long the range",
       fontsize=9, color=ORANGE, va="center")
a.text(0.3, 0.8, "Use a list when you need the values again or need len() or indexing.\n"
                 "Use a generator when you only pass through the values once.", fontsize=9, color=INK, va="center")
a.set_title("a list stores every value; a generator makes them on request", fontsize=10.5)
save(fig, "p8-comprehensions")

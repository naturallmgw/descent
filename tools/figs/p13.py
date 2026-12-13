from style import *
# Lesson P13 figure: how pytest runs a test; the testing pyramid; which tool catches a bug when.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

fig, axes = plt.subplots(1, 3, figsize=(17, 5.8))
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def box(a, x, y, w, h, text, color, size=9.0, mono=False, alpha=0.14, ls="-"):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                               facecolor=color, alpha=alpha, edgecolor=color, lw=1.3, linestyle=ls))
    a.text(x, y, text, fontsize=size, ha="center", va="center", color=INK, family="monospace" if mono else None)

def arrow(a, p, q, color):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3, shrinkA=2, shrinkB=2))

# ---- 1: how pytest runs a test
a = axes[0]
steps = [("finds files named test_*.py", GREY),
         ("collects each test_ function,\none item per parametrize case", BLUE),
         ("builds the fixtures it names\n(marks, tmp_path, rng ...)", TEAL),
         ("calls it: arrange, act, assert", ORANGE)]
ys = [9.0, 7.45, 5.8, 4.3]
for (text, color), y in zip(steps, ys):
    box(a, 5, y, 7.0, 1.05 if "\n" in text else 0.8, text, color, size=8.8)
for y0, y1 in zip(ys, ys[1:]):
    arrow(a, (5, y0 - (0.55 if y0 in (7.45, 5.8) else 0.42)), (5, y1 + (0.55 if y1 in (7.45, 5.8) else 0.42)), GREY)
outcomes = [(".", "passed", GREEN if "GREEN" in globals() else TEAL), ("F", "failed", PINK), ("s", "skipped", GREY), ("x", "xfail", PURPLE)]
for i, (sym, word, color) in enumerate(outcomes):
    x = 1.7 + i * 2.2
    box(a, x, 2.55, 1.9, 1.0, f"{sym}\n{word}", color, size=8.8)
    arrow(a, (5 + (x - 5) * 0.35, 3.88), (x, 3.08), GREY)
a.text(5, 1.05, "A failed assert shows both sides of the comparison,\nbecause pytest rewrites assert statements.",
       fontsize=8.6, ha="center", va="center", color=INK)
a.set_title("what happens when you type pytest", fontsize=10.5)

# ---- 2: the testing pyramid
a = axes[1]
levels = [("static checks: ruff, mypy", "every save, in seconds, no code runs", GOLD),
          ("unit tests", "one function each; hundreds, milliseconds", BLUE),
          ("integration tests", "parts together; tens, seconds", TEAL),
          ("end to end", "whole pipeline; a few, minutes", ORANGE)]
bottom, height = 1.0, 1.85
for i, (name, note, color) in enumerate(levels):
    y0, y1 = bottom + i * height, bottom + (i + 1) * height
    w0, w1 = 4.8 - i * 0.85, 4.8 - (i + 1) * 0.85
    a.add_patch(Polygon([(5 - w0, y0), (5 + w0, y0), (5 + w1, y1 - 0.08), (5 - w1, y1 - 0.08)],
                        closed=True, facecolor=color, alpha=0.16, edgecolor=color, lw=1.3))
    a.text(5, (y0 + y1) / 2 + 0.22, name, fontsize=9.0, ha="center", va="center", color=INK, fontweight="bold")
    a.text(5, (y0 + y1) / 2 - 0.28, note, fontsize=7.9, ha="center", va="center", color=INK)
a.text(5, 0.35, "Many fast, cheap checks at the bottom; few slow, broad ones at the top.",
       fontsize=8.6, ha="center", va="center", color=INK)
a.set_title("the testing pyramid", fontsize=10.5)

# ---- 3: which tool catches a bug when
a = axes[2]
rows = [("ruff", "while you type", "unused imports, bare except,\nmutable defaults, style", GOLD),
        ("mypy", "before running", "wrong types, a None you forgot", PURPLE),
        ("pytest", "before merging", "wrong answers, broken edge cases", BLUE),
        ("pdb", "when a test fails", "step through and inspect values", TEAL),
        ("logging", "while it runs for real", "what happened, when, at what level", ORANGE)]
for i, (tool, when, what, color) in enumerate(rows):
    y = 8.9 - i * 1.75
    box(a, 1.55, y, 2.2, 0.85, tool, color, mono=True, size=9.6)
    a.text(2.95, y + 0.25, when, fontsize=8.7, color=color, va="center", fontweight="bold")
    a.text(2.95, y - 0.3, what, fontsize=8.1, color=INK, va="center")
    if i < len(rows) - 1:
        arrow(a, (1.55, y - 0.45), (1.55, y - 1.3), GREY)
a.text(5, 0.35, "The earlier a bug is caught, the cheaper it is to fix.", fontsize=8.6, ha="center", color=INK)
a.set_title("each tool catches a bug at a different time", fontsize=10.5)
save(fig, "p13-testing")

from style import *
# Lesson P5 figure: an if/elif/else chain, a while loop with break and continue, and range(2, 10, 3).
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Circle

fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.05]})
for a in axes: a.axis("off")

def box(a, x, y, text, color=GREY, w=2.4, h=0.8, fs=9.5):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                               facecolor=color, alpha=0.18, edgecolor=color, lw=1.2))
    a.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, family="monospace")

def diamond(a, x, y, text, color=BLUE, w=4.0, h=1.1, fs=9):
    a.add_patch(Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], closed=True,
                        facecolor=color, alpha=0.18, edgecolor=color, lw=1.2))
    a.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, family="monospace")

def arrow(a, p, q, color=GREY, rad=0.0, label=None, lpos=None, lcolor=None):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.1,
                                connectionstyle=f"arc3,rad={rad}"))
    if label:
        a.text(*lpos, label, fontsize=8.5, color=lcolor or color, ha="center", va="center")

# Panel 1: if / elif / else
a = axes[0]; a.set_xlim(0, 10); a.set_ylim(0, 10.5)
ys = [8.4, 6.2, 4.0]
tests = ["score >= 80", "score >= 65", "score >= 50"]
grades = ['"A"', '"B"', '"C"']
box(a, 3.2, 9.7, "score = 72", GREY, w=2.6, h=0.6)
arrow(a, (3.2, 9.4), (3.2, ys[0] + 0.55))
for i, (y, t, g) in enumerate(zip(ys, tests, grades)):
    diamond(a, 3.2, y, t)
    box(a, 8.0, y, f"return {g}", TEAL, w=2.9, h=0.7)
    arrow(a, (5.2, y), (6.55, y), TEAL, label="True", lpos=(5.9, y + 0.3))
    nxt = ys[i + 1] + 0.55 if i < 2 else 2.15
    arrow(a, (3.2, y - 0.55), (3.2, nxt), ORANGE, label="False", lpos=(2.4, (y - 0.55 + nxt) / 2))
box(a, 3.2, 1.8, 'else: return "F"', ORANGE, w=3.0, h=0.7)
a.text(0.1, 0.6, "Python tests from the top and takes the first True branch.\nFor 72, the first test fails and the second wins: \"B\".",
       fontsize=8.8, color=INK, va="center")
a.set_title("if / elif / else", fontsize=10.5)

# Panel 2: while loop
a = axes[1]; a.set_xlim(-0.8, 10.5); a.set_ylim(0, 10.2)
diamond(a, 3.9, 8.3, "while n != 1", BLUE, w=4.4)
box(a, 3.9, 6.0, "if bad: continue", PURPLE, w=4.6, h=0.7)
box(a, 3.9, 4.3, "if done: break", PINK, w=4.6, h=0.7)
box(a, 3.9, 2.6, "the rest of the body", GREY, w=4.6, h=0.7)
box(a, 8.6, 9.6, "after the loop", TEAL, w=3.4, h=0.7)
arrow(a, (3.9, 7.75), (3.9, 6.35), BLUE, label="True", lpos=(4.55, 7.05))
arrow(a, (3.9, 5.65), (3.9, 4.65))
arrow(a, (3.9, 3.95), (3.9, 2.95))
arrow(a, (6.1, 8.3), (8.6, 9.25), TEAL, rad=0.25, label="False", lpos=(7.6, 8.3))
arrow(a, (1.6, 2.6), (1.75, 8.2), GREY, rad=-0.45)
a.text(-0.2, 4.4, "back to\nthe test", fontsize=8.5, color=GREY, ha="center")
arrow(a, (1.6, 6.0), (1.9, 8.1), PURPLE, rad=-0.35)
a.text(0.55, 7.0, "continue", fontsize=8.5, color=PURPLE, ha="center")
arrow(a, (6.2, 4.3), (8.6, 9.25), PINK, rad=0.3)
a.text(8.4, 5.8, "break", fontsize=8.5, color=PINK, ha="center")
a.text(0.1, 0.6, "The test is checked before every pass. continue jumps back to it;\nbreak leaves the loop at once.",
       fontsize=8.8, color=INK, va="center")
a.set_title("while, continue and break", fontsize=10.5)

# Panel 3: range(2, 10, 3)
a = axes[2]; a.set_xlim(-0.8, 11); a.set_ylim(-1, 10)
a.plot([0, 10.4], [5.5, 5.5], color=INK, lw=1)
for k in range(11):
    a.plot([k, k], [5.35, 5.65], color=INK, lw=1)
    a.text(k, 4.85, str(k), ha="center", fontsize=9, color=INK)
for k in [2, 5, 8]:
    a.add_patch(Circle((k, 5.5), 0.28, color=BLUE, zorder=3))
a.add_patch(Circle((10, 5.5), 0.28, facecolor="none", edgecolor=ORANGE, lw=1.6, zorder=3))
for p, q in [(2, 5), (5, 8)]:
    a.add_patch(FancyArrowPatch((p + 0.2, 6.0), (q - 0.2, 6.0), arrowstyle="-|>", mutation_scale=9,
                                color=BLUE, lw=1.1, connectionstyle="arc3,rad=-0.5"))
    a.text((p + q) / 2, 7.2, "+3", ha="center", fontsize=9, color=BLUE)
a.text(2, 3.9, "start", ha="center", fontsize=9, color=BLUE)
a.text(10, 3.9, "stop\n(never reached)", ha="center", va="top", fontsize=9, color=ORANGE)
a.text(5, 8.9, "for k in range(2, 10, 3):   k = 2, then 5, then 8", ha="center", fontsize=9.5,
       color=INK, family="monospace")
a.text(-0.6, 1.4, "range(10)       → 0, 1, …, 9      (10 numbers)\nrange(10, 0, -3) → 10, 7, 4, 1\nlen(range(a, b, s)) = ⌈(b − a) / s⌉ when b > a",
       fontsize=9, color=INK, family="monospace", va="center")
a.set_title("for and range", fontsize=10.5)
save(fig, "p5-flow")

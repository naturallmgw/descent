from style import *
# Lesson P3 figure: names bound to objects; rebinding an int versus changing a list in place;
# shallow and deep copies of a nested list.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def box(a, x, y, w, h, text, color, size=9, alpha=0.15, family="monospace"):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                               facecolor=color, alpha=alpha, edgecolor=color, lw=1.3))
    a.text(x, y, text, fontsize=size, ha="center", va="center", color=INK, family=family)

def name(a, x, y, text):
    a.text(x, y, text, fontsize=10, ha="right", va="center", color=INK, family="monospace", weight="bold")

def arrow(a, p, q, rad=0.0, color=GREY, ls="-", lw=1.5):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, linestyle=ls,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=4))

def note(a, x, y, text, color=INK, size=8.8, ha="center"):
    a.text(x, y, text, fontsize=size, ha=ha, va="center", color=color)

# ---- 1: assignment binds names to objects
a = axes[0]
a.text(0.3, 9.6, "names", fontsize=9, color=GREY, style="italic")
a.text(5.6, 9.6, "objects", fontsize=9, color=GREY, style="italic")
name(a, 2.4, 8.0, "scores"); name(a, 2.4, 6.6, "backup"); name(a, 2.4, 3.9, "same")
box(a, 6.6, 7.3, 3.6, 1.1, "list  [70, 85]", BLUE, size=10)
box(a, 6.6, 3.9, 3.6, 1.1, "list  [70, 85]", ORANGE, size=10)
arrow(a, (2.55, 8.0), (4.75, 7.5)); arrow(a, (2.55, 6.6), (4.75, 7.1)); arrow(a, (2.55, 3.9), (4.75, 3.9))
note(a, 6.6, 6.2, "one object, two names", BLUE)
note(a, 6.6, 2.8, "a second object with an equal value", ORANGE)
a.text(0.4, 1.55, "scores = [70, 85]   backup = scores   same = [70, 85]", fontsize=8.6, family="monospace", color=INK)
a.text(0.4, 0.75, "scores is backup → True      scores == same → True      scores is same → False",
       fontsize=8.6, color=INK)
a.set_title("assignment ties a name to an object; it never copies", fontsize=10.5)

# ---- 2: rebinding an immutable int versus changing a list in place
a = axes[1]
note(a, 5, 9.55, "n = 5;  m = n;  n += 1", INK, 9.2)
name(a, 2.2, 8.4, "n"); name(a, 2.2, 6.9, "m")
box(a, 6.4, 6.9, 2.2, 0.95, "int  5", GREY, size=10)
box(a, 6.4, 8.5, 2.2, 0.95, "int  6", TEAL, size=10)
arrow(a, (2.35, 8.4), (5.25, 7.1), color=GREY, ls="--", lw=1.1)
arrow(a, (2.35, 8.4), (5.25, 8.5), color=TEAL)
arrow(a, (2.35, 6.9), (5.25, 6.9))
note(a, 5, 5.85, "an int never changes: += builds a new object and moves only n", TEAL, 8.6)

note(a, 5, 4.6, "a = [1, 2];  b = a;  a += [3]", INK, 9.2)
name(a, 2.2, 3.5, "a"); name(a, 2.2, 2.1, "b")
box(a, 6.4, 2.8, 3.0, 1.0, "list  [1, 2, 3]", PURPLE, size=10)
arrow(a, (2.35, 3.5), (4.85, 3.0)); arrow(a, (2.35, 2.1), (4.85, 2.6))
note(a, 5, 1.1, "a list changes in place: += extends the same object,\nso b sees the 3 as well", PURPLE, 8.6)
a.set_title("rebinding a name versus changing an object", fontsize=10.5)

# ---- 3: shallow and deep copies
a = axes[2]
def outer(a, x, y, color):
    a.add_patch(FancyBboxPatch((x - 1.15, y - 0.45), 2.3, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                               facecolor=color, alpha=0.15, edgecolor=color, lw=1.3))
    a.text(x - 0.75, y, "list", fontsize=8.5, ha="center", va="center", color=INK, family="monospace")
    for k, dx in enumerate((0.05, 0.7)):
        a.add_patch(FancyBboxPatch((x + dx - 0.25, y - 0.28), 0.5, 0.56, boxstyle="round,pad=0.01,rounding_size=0.06",
                                   facecolor="white", alpha=0.6, edgecolor=color, lw=1.0))
        a.plot(x + dx, y, "o", color=color, ms=3.5)
    return [(x + 0.05, y), (x + 0.7, y)]

name(a, 1.75, 8.6, "grades"); name(a, 1.75, 6.4, "shallow"); name(a, 1.75, 2.9, "deep")
g = outer(a, 3.3, 8.6, BLUE); s = outer(a, 3.3, 6.4, ORANGE); d = outer(a, 3.3, 2.9, PINK)
for y in (8.6, 6.4, 2.9):
    arrow(a, (1.85, y), (2.12, y), lw=1.2)
box(a, 7.6, 8.7, 3.0, 0.85, '["Ayesha", 81]', BLUE, size=9)
box(a, 7.6, 6.9, 3.0, 0.85, '["Rafi", 74]', BLUE, size=9)
box(a, 7.6, 3.5, 3.0, 0.85, '["Ayesha", 81]', PINK, size=9)
box(a, 7.6, 2.1, 3.0, 0.85, '["Rafi", 74]', PINK, size=9)
for pts in (g, s):
    arrow(a, pts[0], (6.08, 8.7), rad=-0.15, lw=1.2); arrow(a, pts[1], (6.08, 6.9), rad=0.1, lw=1.2)
arrow(a, d[0], (6.08, 3.5), rad=-0.15, lw=1.2); arrow(a, d[1], (6.08, 2.1), rad=0.1, lw=1.2)
note(a, 5.3, 5.35, "shallow = grades.copy(): a new outer list,\nbut the inner lists are shared", ORANGE, 8.6)
note(a, 5.3, 0.9, "deep = copy.deepcopy(grades): the inner lists are copied too", PINK, 8.6)
a.set_title("copying a list of lists", fontsize=10.5)

fig.tight_layout()
save(fig, "p3-names")

from style import *
# Lesson P1 figure: three ways to hand code to the interpreter and what the interpreter does with it;
# why each project gets its own virtual environment.
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, axes = plt.subplots(1, 2, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1.25, 1]})
for a in axes: a.set_xlim(0, 10); a.set_ylim(0, 10); a.axis("off")

def box(a, x, y, w, h, title, lines=(), col=INK, fill=None, tsize=9.5, lsize=8.5, left=False):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.18",
                               facecolor=fill or "none", alpha=0.18 if fill else 1, edgecolor="none" if fill else col, lw=1.0))
    if fill:
        a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.18",
                                   facecolor="none", edgecolor=col, lw=1.0))
    top = y + h / 2 - 0.42
    a.text(x, top, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=col)
    for i, t in enumerate(lines):
        a.text(x - w / 2 + 0.45 if left else x, top - 0.6 - 0.5 * i, t, ha="left" if left else "center", va="center",
               fontsize=lsize, color=INK, family="monospace")

def arrow(a, p, q, col=GREY, lw=1.2):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=col, lw=lw))

# Panel 1: three ways in, one interpreter, output
a = axes[0]
box(a, 1.55, 8.1, 2.7, 1.9, "REPL", [">>> 2 + 3", "5"], col=BLUE, left=True)
box(a, 1.55, 5.4, 2.7, 1.9, "script", ["$ python hello.py", "Hello, world!"], col=ORANGE, left=True)
box(a, 1.55, 2.7, 2.7, 1.9, "notebook", ["In [1]: x = 5", "In [2]: x * 2"], col=TEAL, left=True)
a.text(1.55, 0.85, "a script prints only what you print;\nthe REPL and a notebook also show\nthe value of a last expression", fontsize=7.8, color=INK, ha="center", va="center")
box(a, 5.6, 5.4, 3.2, 7.4, "the interpreter", [], col=PURPLE, fill=PURPLE)
steps = ["source text", "tokens", "syntax tree (AST)", "bytecode", "evaluation loop"]
for i, s in enumerate(steps):
    yy = 7.9 - 1.25 * i
    a.add_patch(FancyBboxPatch((4.35, yy - 0.36), 2.5, 0.72, boxstyle="round,pad=0.03,rounding_size=0.12",
                               facecolor="none", edgecolor=INK, lw=0.8))
    a.text(5.6, yy, s, ha="center", va="center", fontsize=8.8, color=INK)
    if i: arrow(a, (5.6, yy + 1.25 - 0.38), (5.6, yy + 0.38), col=PURPLE, lw=1.0)
a.text(5.6, 1.85, "CPython: compile, then run", ha="center", fontsize=8.3, color=PURPLE)
for yy in (8.1, 5.4, 2.7): arrow(a, (2.95, yy), (3.95, 5.4 + (yy - 5.4) * 0.35))
box(a, 8.75, 5.4, 2.2, 2.6, "output", ["text", "files", "plots"], col=INK)
arrow(a, (7.25, 5.4), (7.6, 5.4))
a.set_title("three ways to give Python your code; one interpreter runs it", fontsize=10.5)

# Panel 2: one Python install, one environment per project
a = axes[1]
box(a, 5.0, 8.65, 5.6, 1.45, "Python 3 installed once", ["the interpreter + standard library"], col=PURPLE)
box(a, 2.45, 4.6, 4.3, 3.9, "project-a/", [".venv/", "  site-packages/", "    numpy 1.26", "analysis.py"], col=BLUE, left=True)
box(a, 7.55, 4.6, 4.3, 3.9, "project-b/", [".venv/", "  site-packages/", "    numpy 2.2", "model.py"], col=ORANGE, left=True)
arrow(a, (3.4, 7.85), (2.6, 6.65), col=BLUE); arrow(a, (6.6, 7.85), (7.4, 6.65), col=ORANGE)
a.text(2.45, 2.0, "source .venv/bin/activate\npip install numpy==1.26", ha="center", fontsize=8.0, color=BLUE, family="monospace")
a.text(7.55, 2.0, "source .venv/bin/activate\npip install numpy", ha="center", fontsize=8.0, color=ORANGE, family="monospace")
a.text(5.0, 0.55, "each environment has its own packages, so upgrading one project\ncannot break another, and the system Python stays clean",
       ha="center", fontsize=8.5, color=INK)
a.set_title("one virtual environment per project", fontsize=10.5)
save(fig, "p1-setup")

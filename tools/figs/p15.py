from style import *
# Lesson P15 figure: a src-layout project; from source to an installed command; resolving versions.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 3, figsize=(17, 6.0), gridspec_kw={"width_ratios": [1.0, 0.95, 1.25]})
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def box(a, x, y, w, h, text, color, size=8.8, alpha=0.15, weight="normal"):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                               facecolor=color, alpha=alpha, edgecolor=color, lw=1.3))
    a.text(x, y, text, fontsize=size, ha="center", va="center", color=INK, weight=weight)

def arrow(a, p, q, rad=0.0, color=GREY):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.4,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=3, shrinkB=3))

# ---- 1: the project folder
a = axes[0]
rows = [("statkit/", 0, None, None),
        ("pyproject.toml", 1, ORANGE, "name, version, dependencies,\ncommands, how to build"),
        ("README.md  LICENSE", 1, GREY, "shown on PyPI; legal terms"),
        ("src/", 1, None, None),
        ("statkit/", 2, BLUE, "the package: the only\ncode that gets installed"),
        ("__init__.py", 3, BLUE, None),
        ("core.py  cli.py", 3, BLUE, None),
        ("__main__.py", 3, BLUE, "python -m statkit"),
        ("tests/", 1, TEAL, "run by pytest,\nnever installed"),
        (".venv/", 1, PURPLE, "this project's own Python\nand packages; not committed")]
for i, (name, depth, color, note) in enumerate(rows):
    y = 9.3 - i * 0.92
    x = 0.3 + depth * 0.55
    a.text(x, y, name, fontsize=9.6, va="center", family="monospace", color=color or INK,
           weight="bold" if color else "normal")
    if note:
        a.text(5.6, y, note, fontsize=8.2, va="center", color=INK)
        a.plot([x + 0.14 * len(name) + 0.15, 5.45], [y, y], color=GREY, lw=0.7, ls=":")
a.set_title("a src-layout project", fontsize=10.5)

# ---- 2: from source to an installed command
a = axes[1]
box(a, 5, 9.0, 7.6, 1.2, "your project folder\npyproject.toml + src/statkit/", ORANGE)
box(a, 5, 6.95, 7.6, 1.2, "build backend (hatchling, setuptools...)\nuv build  or  python -m build", PURPLE)
box(a, 5, 4.9, 7.6, 1.2, "statkit-0.1.0-py3-none-any.whl\na zip: statkit/ + statkit-0.1.0.dist-info/", BLUE)
box(a, 5, 2.85, 7.6, 1.2, "installer (pip, uv)\nchecks hashes, unzips, writes launchers", PURPLE)
box(a, 2.85, 0.75, 3.4, 1.1, "site-packages/\nstatkit/ + dist-info", TEAL, size=8.4)
box(a, 7.15, 0.75, 3.4, 1.1, "bin/statkit\n(the command)", TEAL, size=8.4)
for y0, y1 in [(8.38, 7.57), (6.33, 5.52), (4.28, 3.47)]:
    arrow(a, (5, y0), (5, y1))
arrow(a, (4.0, 2.23), (3.0, 1.32)); arrow(a, (6.0, 2.23), (7.0, 1.32))
arrow(a, (8.8, 4.9), (9.4, 4.9))
a.text(9.45, 4.9, "PyPI", fontsize=8.2, ha="left", va="center", color=INK)
a.set_title("from source to an installed command", fontsize=10.5)

# ---- 3: resolving versions
a = axes[2]
box(a, 5, 9.2, 2.6, 0.9, "app 1.0", GREY, size=9.2)
box(a, 2.0, 7.2, 3.6, 1.15, "tablekit 2.1\nneeds numcore >= 2.0", BLUE, size=8.4)
plots = [("plotkit 1.6\nneeds numcore < 2.0", ORANGE, False, 7.2),
         ("plotkit 1.5\nneeds numcore < 2.0", ORANGE, False, 5.55),
         ("plotkit 1.4\nneeds numcore >= 1.2", TEAL, True, 3.9)]
for text, color, ok, y in plots:
    box(a, 7.9, y, 3.6, 1.15, text, color, size=8.4, alpha=0.15 if ok else 0.08)
    if not ok:
        a.text(10.05, y, "✗", fontsize=15, color=PINK, ha="center", va="center", weight="bold")
    else:
        a.text(10.05, y, "✓", fontsize=15, color=TEAL, ha="center", va="center", weight="bold")
box(a, 4.0, 1.4, 3.6, 1.15, "numcore 2.2\nsatisfies both", TEAL, size=8.6)
arrow(a, (4.2, 8.75), (2.8, 7.8)); arrow(a, (5.8, 8.75), (7.4, 7.8))
arrow(a, (1.9, 6.6), (3.4, 2.0))
arrow(a, (7.4, 3.3), (4.9, 2.0))
a.text(4.75, 4.9, "newest plotkits need\nnumcore < 2.0, but\ntablekit 2.1 needs\n>= 2.0: back up and\ntry an older one",
       fontsize=8.2, ha="center", va="center", color=INK)
a.set_title("resolving versions: backtracking", fontsize=10.5)

save(fig, "p15-packaging")

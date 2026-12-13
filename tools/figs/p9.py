from style import *
# Lesson P9 figure: the path through try / except / else / finally, and how import finds a module.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1]})
for a in axes: a.axis("off")

def box(a, x, y, w, h, text, color, mono=False, size=9.2):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                               facecolor=color, alpha=0.14, edgecolor=color, lw=1.3))
    a.text(x, y, text, fontsize=size, ha="center", va="center", color=INK,
           family="monospace" if mono else None)

def arrow(a, p, q, color, label=None, lx=0, ly=0, ha="left"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.3,
                                shrinkA=2, shrinkB=2))
    if label:
        a.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=8.6, color=color, ha=ha, va="center")

a = axes[0]; a.set_xlim(0, 10.2); a.set_ylim(0, 10)
box(a, 5, 9.0, 4.4, 0.9, "try:  the code that might fail", BLUE)
box(a, 2.2, 6.6, 3.6, 1.1, "else:\nruns only if nothing failed", TEAL)
box(a, 7.8, 6.6, 3.8, 1.1, "except ValueError:\nruns if that error happened", ORANGE)
box(a, 5, 4.0, 4.6, 1.1, "finally:\nruns every time, error or not", PURPLE)
box(a, 2.2, 1.4, 3.6, 1.0, "the program carries on", TEAL)
box(a, 7.8, 1.4, 3.8, 1.0, "no except matched:\nthe error goes up to the caller", PINK)
arrow(a, (4.0, 8.55), (2.6, 7.2), TEAL, "no error", -0.25, 0.15, "right")
arrow(a, (6.0, 8.55), (7.4, 7.2), ORANGE, "error raised", 0.25, 0.15)
arrow(a, (2.6, 6.05), (4.1, 4.6), TEAL)
arrow(a, (7.4, 6.05), (5.9, 4.6), ORANGE, "handled", 0.25, 0.1)
a.plot([7.25, 9.9, 9.9], [9.0, 9.0, 4.0], color=PINK, lw=1.3)
arrow(a, (9.9, 4.0), (7.35, 4.0), PINK)
a.text(9.75, 8.55, "an error no\nexcept names", fontsize=8.4, color=PINK, ha="right", va="center")
arrow(a, (4.0, 3.45), (2.6, 1.95), TEAL)
arrow(a, (6.0, 3.45), (7.4, 1.95), PINK)
a.set_title("which blocks run when", fontsize=10.5)

a = axes[1]; a.set_xlim(-0.4, 10.4); a.set_ylim(0, 10)
box(a, 5, 9.1, 3.8, 0.8, "import stats_tools", INK if False else BLUE, mono=True, size=9.8)
box(a, 5, 7.6, 4.4, 0.85, "1. already in sys.modules?", PURPLE)
arrow(a, (5, 8.7), (5, 8.05), BLUE)
box(a, 8.9, 7.6, 2.4, 0.85, "use the cached\nmodule object", PURPLE, size=8.6)
arrow(a, (7.2, 7.6), (7.7, 7.6), PURPLE)
a.text(7.45, 7.9, "yes", fontsize=8.6, color=PURPLE, ha="center")
arrow(a, (5, 7.15), (5, 6.45), BLUE, "no", 0.15, 0)
a.text(5, 6.15, "2. look in each folder of sys.path, in order:", fontsize=9.2, ha="center", color=INK, fontweight="bold")
folders = ["the script's own folder (or the current one)", "folders named in PYTHONPATH",
           "the standard library", "site-packages: what pip installed"]
for i, f in enumerate(folders):
    y = 5.45 - i * 0.62
    a.add_patch(FancyBboxPatch((1.4, y - 0.24), 7.2, 0.48, boxstyle="round,pad=0.02,rounding_size=0.1",
                               facecolor=ORANGE, alpha=0.10 + 0.05 * (i == 0), edgecolor=ORANGE, lw=0.9))
    a.text(1.6, y, f"{i + 1})  {f}", fontsize=8.7, color=INK, va="center")
a.text(8.75, 5.45, "stats_tools.py\nfound here", fontsize=8.4, color=ORANGE, va="center")
arrow(a, (6.0, 3.35), (6.0, 2.75), TEAL, "first match wins", 0.15, 0)
box(a, 6.0, 2.2, 5.8, 0.9, "3. run the file once, top to bottom, and store\nthe module in sys.modules", TEAL, size=8.8)
arrow(a, (6.0, 1.72), (6.0, 1.15), TEAL)
box(a, 6.0, 0.7, 5.8, 0.75, "4. bind the name stats_tools in your file", TEAL, size=8.8)
arrow(a, (1.4, 3.6), (0.7, 3.0), PINK)
a.text(-0.3, 2.65, "in none of them:\nModuleNotFoundError", fontsize=8.4, color=PINK, va="center")
a.set_title("how import finds a module", fontsize=10.5)
save(fig, "p9-errors-and-imports")

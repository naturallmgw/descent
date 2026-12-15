from style import *
# Lesson X6 figure: where harm enters a machine-learning system, and the loan model's rates by group.
# The right panel reruns cell 1 of the lesson (the cell's own code, read from the lesson page).
import io, os, re, sys, types, tempfile, contextlib
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

site = os.getcwd()
mdx = open(os.path.join(site, "src/pages/lessons/responsible-machine-learning.mdx")).read()
cells = re.findall(r'<Run title="[^"]*">\s*```python\n(.*?)```\s*</Run>', mdx, re.S)
_ph = types.ModuleType("pyodide.http")
_ph.open_url = lambda url: io.StringIO(open(os.path.join(site, "public", re.sub(r"^(\.\./)+", "", url))).read())
sys.modules["pyodide"] = types.ModuleType("pyodide"); sys.modules["pyodide.http"] = _ph
os.chdir(tempfile.mkdtemp(prefix="x6fig-"))
ns = {"__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(cells[0], ns); plt.close("all")
os.chdir(site)
test, p = ns["test"], ns["p"]
y = test.repaid.to_numpy().astype(bool); g = test.group.to_numpy()

def rates(cut_a, cut_b):
    ok = np.where(g == "A", p >= cut_a, p >= cut_b)
    out = {}
    for grp in "AB":
        m = g == grp
        out[grp] = [ok[m].mean(), ok[m & y].mean(), ok[m & ~y].mean(), y[m & ok].mean()]
    return out

one, two = rates(0.75, 0.75), rates(0.75, 0.65)

fig, axes = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw={"width_ratios": [1.15, 1]})
a = axes[0]
a.axis("off"); a.set_xlim(0, 12); a.set_ylim(0, 10)

def box(a, x, y, w, h, color, text="", alpha=0.18, fs=9.5):
    for fc, al in [(color, alpha), ("none", 1)]:
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15", fc=fc, ec=color, alpha=al, lw=1.2))
    if text:
        a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)

def arrow(a, p, q, color=GREY, ls="-", rad=0.0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.4, ls=ls,
                                connectionstyle=f"arc3,rad={rad}"))

a.set_title("Where harm enters, and what to check at each step", fontsize=11.5)
steps = [
    (0.2, 7.6, BLUE, "1  the world\npast unfairness is in the\ndata; ask if ML should decide"),
    (4.2, 7.6, ORANGE, "2  the data\nwho is missing; what was\nmeasured; proxies for groups"),
    (8.2, 7.6, PURPLE, "3  the labels\npast decisions, or the real\noutcome? audit them"),
    (8.2, 4.2, TEAL, "4  the model\nrates by group, calibration,\nexplanations, privacy leaks"),
    (8.2, 0.8, PINK, "5  the threshold\nwhich errors to equalise;\na decision for people"),
    (4.2, 0.8, GOLD, "6  the decision\nreasons and recourse for\neach person; a way to appeal"),
    (0.2, 0.8, BLUE, "7  feedback\nonly approved loans get\noutcomes for the next model"),
]
W, H = 3.6, 1.9
for x, y0, col, t in steps:
    box(a, x, y0, W, H, col, t, fs=9.2)
arrow(a, (3.85, 8.55), (4.15, 8.55)); arrow(a, (7.85, 8.55), (8.15, 8.55))
arrow(a, (10.0, 7.55), (10.0, 6.15)); arrow(a, (10.0, 4.15), (10.0, 2.75))
arrow(a, (8.15, 1.75), (7.85, 1.75)); arrow(a, (4.15, 1.75), (3.85, 1.75))
arrow(a, (2.0, 2.75), (2.0, 7.55), BLUE, ls="--")
a.text(2.25, 5.15, "the next model trains on\ndata shaped by this one's\ndecisions", fontsize=9, color=INK, style="italic", va="center")
a.text(6.0, 5.15, "document every choice\nin a model card", fontsize=9, color=INK, style="italic", va="center", ha="center")

a = axes[1]
labels = ["approved", "repayers approved\n(TPR)", "defaulters approved\n(FPR)", "approved who repay\n(precision)"]
x = np.arange(4); w = 0.2
for k, (grp, col) in enumerate([("A", BLUE), ("B", ORANGE)]):
    a.bar(x + (2 * k - 1.5) * w, one[grp], w, color=col, alpha=0.85, label=f"group {grp}, one threshold 0.75")
    a.bar(x + (2 * k - 0.5) * w, two[grp], w, color="none", edgecolor=col, hatch="///", lw=1.2,
          label=f"group {grp}, thresholds A 0.75, B 0.65")
a.set_xticks(x); a.set_xticklabels(labels, fontsize=9.2)
a.set_ylim(0, 1.12); a.set_ylabel("share"); a.grid(axis="x", visible=False)
a.set_title("The loan model on its test set (made-up data)", fontsize=11.5)
a.legend(loc="upper left", fontsize=8.8, ncol=2)
plt.tight_layout()
save(fig, "x6-responsible")

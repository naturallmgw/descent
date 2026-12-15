from style import *
# Lesson X5 figure: the life of a deployed model, and the silent failure that monitoring has to catch.
# The right panel reruns cells 1 to 6 of the lesson (the cells' own code, read from the lesson page).
import io, os, re, sys, types, tempfile, contextlib
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

site = os.getcwd()
mdx = open(os.path.join(site, "src/pages/lessons/deploying-a-model.mdx")).read()
cells = re.findall(r'<Run title="[^"]*">\s*```python\n(.*?)```\s*</Run>', mdx, re.S)
_ph = types.ModuleType("pyodide.http")
_ph.open_url = lambda url: io.StringIO(open(os.path.join(site, "public", re.sub(r"^(\.\./)+", "", url))).read())
sys.modules["pyodide"] = types.ModuleType("pyodide"); sys.modules["pyodide.http"] = _ph
os.chdir(tempfile.mkdtemp(prefix="x5fig-"))
ns = {"__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()):
    for c in cells[:6]:
        exec(c, ns); plt.close("all")
os.chdir(site)
logs = ns["logs"]

fig, axes = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw={"width_ratios": [1.15, 1]})
a = axes[0]
a.axis("off"); a.set_xlim(0, 12); a.set_ylim(0, 10)

def box(a, x, y, w, h, color, text="", alpha=0.18, fs=9.5, weight="normal"):
    for fc, al in [(color, alpha), ("none", 1)]:
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15", fc=fc, ec=color, alpha=al, lw=1.2))
    if text:
        a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight)

def arrow(a, p, q, color=GREY, ls="-", rad=0.0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.4, ls=ls,
                                connectionstyle=f"arc3,rad={rad}"))

a.set_title("A model's life after training is a loop", fontsize=11.5)
steps = [  # (x, y, colour, text)
    (0.2, 7.6, BLUE, "1  train\nmodel + preprocessing\nin one pipeline"),
    (4.2, 7.6, ORANGE, "2  package\nmodel file, code version,\nmeta.json with a hash"),
    (8.2, 7.6, PURPLE, "3  smoke test\nhash, versions, golden\nexamples, one request"),
    (8.2, 4.2, TEAL, "4  shadow, then live\nanswers compared on\nreal traffic first"),
    (8.2, 0.8, PINK, "5  monitor\ninputs, outputs, audited\nlabels; not confidence"),
    (4.2, 0.8, GOLD, "6  alarm: drift\nlabel recent requests,\nmeasure, find the cause"),
    (0.2, 0.8, BLUE, "7  retrain as a new version\nold versions kept:\nrollback is one file"),
]
W, H = 3.6, 1.9
for x, y, col, t in steps:
    box(a, x, y, W, H, col, t, fs=9.2)
arrow(a, (3.85, 8.55), (4.15, 8.55)); arrow(a, (7.85, 8.55), (8.15, 8.55))
arrow(a, (10.0, 7.55), (10.0, 6.15)); arrow(a, (10.0, 4.15), (10.0, 2.75))
arrow(a, (8.15, 1.75), (7.85, 1.75)); arrow(a, (4.15, 1.75), (3.85, 1.75))
arrow(a, (2.0, 2.75), (2.0, 7.55), BLUE, rad=0.0)
a.text(2.25, 5.15, "then package, test\nand release it again\nas version 1.1", fontsize=9, color=INK, style="italic", va="center")
a.text(6.0, 5.15, "a failed test or a bad\nshadow result stops the\nrelease before any user\nsees it", fontsize=9, color=INK, style="italic", va="center", ha="center")

# ---- right: the silent failure (cell 6)
a = axes[1]
day = logs.groupby("day")
conf = day.confidence.mean()
aud = logs[logs.audited].groupby("day").apply(lambda g: (g.digit == g.true).mean())
a.axvspan(14.5, 28.5, color=GOLD, alpha=0.1, lw=0)
a.plot(conf.index, 100 * conf.values, "-o", ms=3.5, color=BLUE, label="mean confidence the model reports")
a.plot(aud.index, 100 * aud.values, "-o", ms=3.5, color=ORANGE, label="accuracy on audited requests (known 3 days later)")
a.set_ylim(0, 112); a.set_xlim(0.5, 28.5)
a.set_xlabel("day"); a.set_ylabel("percent")
a.set_title("The silent failure: confidence stays high as accuracy falls", fontsize=11.5)
a.text(15.2, 111, "day 15: the app's new camera\nphotographs doors from further back", fontsize=9, color=INK, va="top")
a.legend(loc="lower left", fontsize=9.2)
plt.tight_layout()
save(fig, "x5-deploy")

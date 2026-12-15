from style import *
# Lesson X4 figure: the five inputs a run depends on and the record that lets it be rerun; one run is not a result.
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

fig, axes = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw={"width_ratios": [1.25, 1]})
a = axes[0]
a.axis("off"); a.set_xlim(0, 12); a.set_ylim(0, 10)

def box(a, x, y, w, h, color, text="", alpha=0.18, fs=9.5, weight="normal"):
    for fc, al in [(color, alpha), ("none", 1)]:
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15", fc=fc, ec=color, alpha=al, lw=1.2))
    if text:
        a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight)

def arrow(a, p, q, color=GREY, ls="-"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.4, ls=ls))

# ---- left: a run is a function of five inputs
a.set_title("A run depends on five things; record all five", fontsize=11.5)
inputs = [("code", "the git commit", BLUE), ("config", "one file of settings, hashed", ORANGE),
          ("data", "a hash of the file, a copy kept", TEAL), ("environment", "library versions, locked", PURPLE),
          ("seeds", "one stream per source of chance", PINK)]
for k, (name, how, col) in enumerate(inputs):
    yk = 8.55 - k * 1.75
    box(a, 0.1, yk, 3.6, 1.25, col, f"{name}\n{how}", fs=9.3)
    arrow(a, (3.75, yk + 0.62), (4.75, 5.05), col)
box(a, 4.8, 4.35, 2.2, 1.4, GREY, "the run", fs=10.5, alpha=0.15, weight="bold")
arrow(a, (7.05, 5.05), (7.85, 5.05))
box(a, 7.9, 3.65, 4.0, 2.8, GOLD, "run record\nruns/<id>/run.json\n\nthe five inputs, the metrics\nand a hash of every prediction", fs=9.2, alpha=0.18)
arrow(a, (9.9, 3.6), (9.9, 2.35), GOLD)
box(a, 7.9, 0.4, 4.0, 1.9, GREY, "a year later: check each input,\nrestore the data by its hash,\nrerun, and compare every\nprediction", fs=9.2, alpha=0.1)
a.text(9.9, 7.4, "without any one of them,\n\"it gave 98% last spring\"\ncannot be checked", ha="center", va="center", fontsize=9.2, color=INK, style="italic")

# ---- right: one run is not a result (same procedure as cells 5 and 6)
X, y = load_digits(return_X_y=True)
def acc(seed, n_trees):
    split_seed, model_seed = (int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(2))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=split_seed)
    return 100 * RandomForestClassifier(n_estimators=n_trees, random_state=model_seed).fit(X_tr, y_tr).score(X_te, y_te)
seeds = range(10)
a30, a100 = np.array([acc(s, 30) for s in seeds]), np.array([acc(s, 100) for s in seeds])
a = axes[1]
for s in seeds:
    a.plot([0, 1], [a30[s], a100[s]], "-", color=GREY, lw=1.2, alpha=0.8)
a.scatter(np.zeros(10), a30, s=45, color=ORANGE, zorder=3, label="30 trees")
a.scatter(np.ones(10), a100, s=45, color=BLUE, zorder=3, label="100 trees")
a.plot([-0.12, 0.12], [a30.mean()] * 2, color=ORANGE, lw=3); a.plot([0.88, 1.12], [a100.mean()] * 2, color=BLUE, lw=3)
a.set_xlim(-0.6, 1.9); a.set_xticks([0, 1], ["30 trees", "100 trees"])
a.set_ylabel("test accuracy (%) on 450 digits")
a.set_title("One run is not a result: compare across seeds", fontsize=11.5)
d = a100 - a30
a.text(1.25, a100.max() - 0.1, f"10 seeds, one line each:\nthe same split for both\nforests\n\nthe clouds overlap,\nbut every line rises:\n+{d.mean():.2f} points on average,\nfrom +{d.min():.2f} to +{d.max():.2f}",
       fontsize=9.2, color=INK, va="top")
a.grid(axis="x", visible=False)
plt.tight_layout()
save(fig, "x4-experiments")

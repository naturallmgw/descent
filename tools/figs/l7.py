import numpy as np, matplotlib.pyplot as plt
from style import *

rng = np.random.default_rng(0)
inc = rng.normal(50000, 15000, 60); age = rng.normal(40, 12, 60)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
ax = axs[0]; ax.scatter(inc, age, color=BLUE, s=16)
ax.set_xlabel("income"); ax.set_ylabel("age"); ax.set_xlim(0, 100000); ax.set_ylim(0, 100000 * 0.42)
ax.set_title("Raw units: distance is almost all income", fontsize=11)
ax.text(2000, 30000, "same axes scale: the age differences\nare invisible next to income's", fontsize=9.5)
zi = (inc - inc.mean()) / inc.std(); za = (age - age.mean()) / age.std()
ax = axs[1]; ax.scatter(zi, za, color=ORANGE, s=16); ax.set_aspect("equal")
ax.set_xlabel("income, standardised"); ax.set_ylabel("age, standardised"); ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3, 3)
ax.set_title("Standardised: both features count", fontsize=11)
fig.tight_layout(); save(fig, "l7-scaling")

fig, ax = plt.subplots(figsize=(11, 4.4)); ax.axis("off"); ax.grid(False); ax.set_xlim(0, 11); ax.set_ylim(0, 6.0)
def box(x, y, w, h, c, t, fs=9.5):
    ax.add_patch(plt.Rectangle((x, y), w, h, color=c, alpha=0.28, lw=0)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
box(0, 1.6, 1.6, 2.2, GREY, "raw table\n(numbers,\ncategories,\ntext,\nblanks)")
rows = [(4.1, BLUE, "numeric columns", "fill blanks → scale"), (2.55, PURPLE, "category columns", "fill blanks → one-hot"), (1.0, TEAL, "text column", "TF-IDF word counts")]
for y, c, a, b in rows:
    box(2.3, y, 2.0, 0.95, c, a); box(4.7, y, 2.6, 0.95, c, b)
    ax.annotate("", (2.3, y + 0.47), (1.6, 2.7), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
    ax.annotate("", (4.7, y + 0.47), (4.3, y + 0.47), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
    ax.annotate("", (7.8, 2.7), (7.3, y + 0.47), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
box(7.8, 1.6, 1.4, 2.2, GOLD, "joined\nfeature\nmatrix")
ax.annotate("", (9.5, 2.7), (9.2, 2.7), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
box(9.5, 1.9, 1.5, 1.6, ORANGE, "model")
ax.add_patch(plt.Rectangle((2.15, 0.85), 5.3, 4.75, fill=False, ls="--", color=INK, lw=1))
ax.text(4.8, 5.3, "ColumnTransformer", ha="center", fontsize=10.5, weight="bold")
ax.add_patch(plt.Rectangle((2.0, 0.15), 9.1, 5.7, fill=False, ls=":", color=INK, lw=1))
ax.text(6.5, 0.35, "Pipeline: every step learns from training data only, inside each cross-validation fold", ha="center", fontsize=10)
save(fig, "l7-pipeline")

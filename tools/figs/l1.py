import numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from style import *

fig, axs = plt.subplots(1, 3, figsize=(12, 3.9))
X, y = make_blobs(n_samples=80, centers=[[-1.5, -1], [1.5, 1]], cluster_std=0.8, random_state=2)
ax = axs[0]
clf = LogisticRegression().fit(X, y)
xx, yy = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-4, 4, 200))
zz = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], colors=[BLUE, ORANGE], alpha=0.12)
ax.scatter(*X[y == 0].T, color=BLUE, s=18, label="label: spam")
ax.scatter(*X[y == 1].T, color=ORANGE, s=18, marker="s", label="label: not spam")
ax.set_title("Supervised: learn from\nexamples with answers", fontsize=11)
ax.legend(fontsize=8.5, loc="upper left"); ax.set_xticks([]); ax.set_yticks([])
ax = axs[1]
X2, y2 = make_blobs(n_samples=120, centers=[[-2, 1.5], [2, 1.5], [0, -2]], cluster_std=0.7, random_state=4)
ax.scatter(*X2.T, color=GREY, s=16)
from matplotlib.patches import Ellipse
for c, col in zip([[-2, 1.5], [2, 1.5], [0, -2]], (TEAL, PURPLE, PINK)):
    ax.add_patch(Ellipse(c, 3.2, 3.2, fill=False, color=col, lw=2, ls="--"))
ax.set_title("Unsupervised: find structure\nin examples without answers", fontsize=11)
ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.5, 4); ax.set_xticks([]); ax.set_yticks([])
ax = axs[2]; ax.grid(False)
for i in range(5):
    for j in range(4):
        ax.add_patch(plt.Rectangle((i, j), 0.96, 0.96, color=GREY, alpha=0.18))
ax.add_patch(plt.Rectangle((4, 3), 0.96, 0.96, color=GOLD, alpha=0.7)); ax.text(4.48, 3.48, "+10", ha="center", va="center", fontsize=11, weight="bold")
ax.add_patch(plt.Rectangle((2, 1), 0.96, 0.96, color=PINK, alpha=0.6)); ax.text(2.48, 1.48, "−10", ha="center", va="center", fontsize=11, weight="bold")
ax.plot(0.48, 0.48, "o", color=BLUE, ms=16); ax.text(0.48, -0.05, "agent", ha="center", va="top", fontsize=9.5, color=BLUE)
path = [(0.48, 0.48), (1.48, 0.48), (1.48, 1.48), (1.48, 2.48), (2.48, 2.48), (3.48, 2.48), (3.48, 3.48), (4.2, 3.48)]
for a, b in zip(path[:-1], path[1:]):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6))
ax.set_xlim(-0.1, 5); ax.set_ylim(-0.5, 4); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Reinforcement: learn by acting\nand collecting rewards", fontsize=11)
fig.tight_layout(); save(fig, "l1-types")

rng = np.random.default_rng(0)
f = lambda x: np.sin(2 * np.pi * x)
xt = np.sort(rng.random(15)); yt = f(xt) + rng.normal(0, 0.2, 15)
xv = rng.random(200); yv = f(xv) + rng.normal(0, 0.2, 200)
keep = (xv > xt.min()) & (xv < xt.max()); xv, yv = xv[keep], yv[keep]   # new data in the same range
fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
xs = np.linspace(0, 1, 400)
for ax, d, title in zip(axs, (1, 4, 10), ("too simple", "about right", "memorises the noise")):
    c = np.polyfit(xt, yt, d)
    tr = np.mean((np.polyval(c, xt) - yt) ** 2); te = np.mean((np.polyval(c, xv) - yv) ** 2)
    ax.plot(xs, f(xs), color=GREY, lw=1.5, ls="--", label="the true pattern")
    ax.plot(xs, np.polyval(c, xs), color=PURPLE, label="the model")
    ax.scatter(xt, yt, color=BLUE, s=22, zorder=5, label="training data")
    ax.set_ylim(-1.8, 1.8); ax.set_xticks([])
    ax.set_title(f"degree {d}: {title}\ntraining error {tr:.3f}, new-data error {te:.2f}", fontsize=10.5)
    print(d, tr, te)
axs[0].legend(fontsize=8.5, loc="lower left")
fig.tight_layout(); save(fig, "l1-fit")

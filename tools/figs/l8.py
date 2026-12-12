import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from style import *
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier

X, y = make_moons(200, noise=0.3, random_state=0)
Xt, yt = make_moons(1000, noise=0.3, random_state=1)
xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.6, 2.1, 240))
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, k in zip(axes, (1, 15, 100)):
    m = KNeighborsClassifier(k).fit(X, y)
    Z = m.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[0, 0.5, 1], colors=[BLUE, ORANGE], alpha=0.18)
    ax.contour(xx, yy, Z, levels=[0.5], colors=[INK], linewidths=1.2)
    ax.scatter(*X[y == 0].T, s=12, color=BLUE); ax.scatter(*X[y == 1].T, s=12, color=ORANGE, marker="s")
    tr, te = m.score(X, y), m.score(Xt, yt)
    ax.set_title(f"k = {k}", fontsize=11); ax.grid(False)
    ax.text(0.02, 0.02, f"train {tr:.0%}, new data {te:.0%}", transform=ax.transAxes, fontsize=9.5)
    print(k, tr, te)
axes[0].set_ylabel("x₂"); [a.set_xlabel("x₁") for a in axes]
save(fig, "l8-boundaries")

# curse of dimensionality: nearest vs farthest distance
rng = np.random.default_rng(0)
dims = [1, 2, 3, 5, 10, 20, 50, 100, 300, 1000]
ratio = []
for d in dims:
    P = rng.random((500, d)); q = rng.random(d)
    dist = np.linalg.norm(P - q, axis=1); ratio.append(dist.min() / dist.max())
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.semilogx(dims, ratio, "o-", color=PURPLE)
ax.set_xlabel("number of features (dimensions)"); ax.set_ylabel("nearest ÷ farthest distance")
ax.set_ylim(0, 1); ax.set_title("In many dimensions, every point is about equally far away", fontsize=11)
for d, r in zip(dims, ratio):
    if d in (2, 10, 100, 1000): ax.annotate(f"{r:.2f}", (d, r), textcoords="offset points", xytext=(4, -14), fontsize=9.5)
save(fig, "l8-curse"); print([round(r, 3) for r in ratio])

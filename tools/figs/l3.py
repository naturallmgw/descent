import numpy as np, matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, Lasso, lasso_path
from sklearn.preprocessing import StandardScaler
from style import *

# polynomial degree: train vs validation
rng = np.random.default_rng(1)
f = lambda x: np.sin(2 * np.pi * x)
xt = rng.random(30); yt = f(xt) + rng.normal(0, 0.25, 30)
xv = rng.uniform(xt.min(), xt.max(), 300); yv = f(xv) + rng.normal(0, 0.25, 300)
degs = range(0, 13); tr, va = [], []
for d in degs:
    c = np.polyfit(xt, yt, d); tr.append(np.mean((np.polyval(c, xt) - yt) ** 2)); va.append(np.mean((np.polyval(c, xv) - yv) ** 2))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(degs, tr, "o-", color=BLUE, label="training error")
ax.plot(degs, va, "s-", color=ORANGE, label="validation error")
b = int(np.argmin(va)); ax.axvline(b, color=GREY, ls="--", lw=1.4); ax.text(b + 0.15, 0.55, f"best: degree {b}", fontsize=10.5)
ax.set_yscale("log"); ax.set_xlabel("polynomial degree"); ax.set_ylabel("mean squared error")
ax.legend(loc="lower left"); ax.set_title("More flexible models always fit training data better, but not new data")
save(fig, "l3-poly"); print("best degree", b, [round(v, 3) for v in va])

# geometry of L1 vs L2
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
w1, w2 = np.meshgrid(np.linspace(-1.5, 3, 300), np.linspace(-1.5, 3, 300))
c0 = np.array([2.0, 0.6]); A = np.array([[1.0, 0.3], [0.3, 1.0]])
d = np.stack([w1 - c0[0], w2 - c0[1]], -1); L = np.einsum("...i,ij,...j->...", d, A, d)
for ax, kind in zip(axs, ("L2", "L1")):
    ax.contour(w1, w2, L, levels=[0.05, 0.25, 0.6, 1.1, 1.8, 2.7], colors=BLUE, linewidths=1.3)
    ax.plot(*c0, "o", color=BLUE); ax.annotate("least squares\n(no penalty)", c0, (-1.35, 2.45), color=BLUE, fontsize=10, arrowprops=dict(arrowstyle="->", color=BLUE))
    t = np.linspace(0, 2 * np.pi, 400)
    if kind == "L2":
        # find the point on the circle radius r minimising L
        r = 1.0; pts = np.c_[r * np.cos(t), r * np.sin(t)]
        ax.fill(pts[:, 0], pts[:, 1], color=PURPLE, alpha=0.2); ax.plot(pts[:, 0], pts[:, 1], color=PURPLE)
        title = "Ridge (L2): a circle,\nthe solution shrinks but rarely hits zero"
    else:
        r = 1.0; pts = np.array([[r, 0], [0, r], [-r, 0], [0, -r], [r, 0]])
        ax.fill(pts[:, 0], pts[:, 1], color=TEAL, alpha=0.2); ax.plot(pts[:, 0], pts[:, 1], color=TEAL)
        tt = np.linspace(0, 1, 400); edge = np.r_[np.c_[1 - tt, tt], np.c_[-tt, 1 - tt], np.c_[tt - 1, -tt], np.c_[tt, tt - 1]]
        pts = edge
        title = "Lasso (L1): a diamond,\nthe solution often lands on a corner: w₂ = 0"
    dd = pts - c0; Ls = np.einsum("ni,ij,nj->n", dd, A, dd); best = pts[np.argmin(Ls)]
    ax.plot(*best, "*", color=PINK, ms=16, zorder=6)
    ax.annotate(f"penalised solution\n({best[0]:.2f}, {best[1]:.2f})", best, (0.6, -1.35), color=PINK, fontsize=9.5, arrowprops=dict(arrowstyle="->", color=PINK))
    print(kind, best)
    ax.axhline(0, color=INK, lw=0.8); ax.axvline(0, color=INK, lw=0.8)
    ax.set_aspect("equal"); ax.set_xlabel("w₁"); ax.set_ylabel("w₂"); ax.set_title(title, fontsize=10.5)
fig.tight_layout(); save(fig, "l3-geometry")

# coefficient paths
rng = np.random.default_rng(0)
n, p = 100, 8
X = rng.normal(size=(n, p)); X[:, 1] = X[:, 0] + rng.normal(0, 0.3, n)
w = np.array([3, 0, -2, 0, 1.5, 0, 0, 0.5]); y = X @ w + rng.normal(0, 1, n)
X = StandardScaler().fit_transform(X)
alphas = np.logspace(-3, 3, 60)
ridge = np.array([Ridge(alpha=a * n).fit(X, y).coef_ for a in alphas])
la, lcoef, _ = lasso_path(X, y, alphas=np.logspace(-3, 0.7, 60))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
cols = [BLUE, ORANGE, PURPLE, TEAL, PINK, GOLD, GREY, INK]
for j in range(p):
    axs[0].plot(alphas, ridge[:, j], color=cols[j], lw=1.8)
    axs[1].plot(la, lcoef[j], color=cols[j], lw=1.8, label=f"w{j + 1}")
for ax, t in zip(axs, ("Ridge: every weight shrinks smoothly", "Lasso: weights drop to exactly zero one by one")):
    ax.set_xscale("log"); ax.invert_xaxis(); ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("penalty strength α (weaker to the right)"); ax.set_title(t, fontsize=11)
axs[0].set_ylabel("coefficient"); axs[1].legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout(); save(fig, "l3-paths")

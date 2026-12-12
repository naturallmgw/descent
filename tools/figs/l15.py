import numpy as np, matplotlib.pyplot as plt
from style import *
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

rng = np.random.default_rng(1)
X = rng.multivariate_normal([0, 0], [[3, 1.7], [1.7, 1.4]], 200)
Xc = X - X.mean(0); U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
var = S ** 2 / (len(X) - 1); ratio = var / var.sum(); print(ratio)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
a1.scatter(*Xc.T, s=10, color=GREY)
for k, c in zip(range(2), (BLUE, ORANGE)):
    v = Vt[k] * 2 * np.sqrt(var[k])
    a1.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.4))
    a1.text(-5.7, 3.9 - 0.7 * k, f"PC{k + 1}: {ratio[k]:.0%} of the variance", color=c, fontsize=10.5, weight="bold")
a1.set_aspect("equal"); a1.set_title("The directions of greatest spread", fontsize=11); a1.set_xlim(-6, 6); a1.set_ylim(-4.5, 4.5)
z = Xc @ Vt[0]; proj = np.outer(z, Vt[0])
for p, q in zip(Xc[::4], proj[::4]): a2.plot([p[0], q[0]], [p[1], q[1]], color=GREY, lw=0.6)
a2.scatter(*Xc.T, s=8, color=GREY, alpha=0.6); a2.scatter(*proj.T, s=10, color=BLUE)
a2.axline((0, 0), Vt[0], color=BLUE, lw=1)
a2.set_aspect("equal"); a2.set_title("Keep 1 number per point: its position along PC1", fontsize=11); a2.set_xlim(-6, 6); a2.set_ylim(-4.5, 4.5)
save(fig, "l15-pca")

Xd, yd = load_digits(return_X_y=True); Xd, yd = Xd[:1000], yd[:1000]
P = PCA(2).fit_transform(Xd); T = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(Xd)
pal = [BLUE, ORANGE, TEAL, PURPLE, PINK, GOLD, "#ef4444", "#22c55e", "#64748b", "#0ea5e9"]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 5))
for ax, E, name in zip(axs, (P, T), ("PCA: the best flat 2D view", "t-SNE: neighbours kept together")):
    for d in range(10):
        ax.scatter(*E[yd == d].T, s=6, color=pal[d], alpha=0.75)
        cx, cy = np.median(E[yd == d], axis=0); ax.text(cx, cy, str(d), fontsize=14, weight="bold", ha="center", va="center", color=INK)
    ax.set_title(name, fontsize=11); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
save(fig, "l15-embed")

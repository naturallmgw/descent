import numpy as np, matplotlib.pyplot as plt
from style import *
from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture

X, _ = make_blobs(300, centers=[[-2, -1], [2, -1.5], [0, 2.2]], cluster_std=0.9, random_state=4)
rng = np.random.default_rng(2)
C = X[rng.choice(len(X), 3, replace=False)] + np.array([[0, 0.5], [0.3, 0], [0, 0]])
C = np.array([[-0.5, -2.5], [0.2, -2.0], [0.6, -1.6]])  # a poor start, to show the steps
cols = [BLUE, ORANGE, TEAL]
fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharex=True, sharey=True)
for step, ax in enumerate(axs):
    lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(2), 1)
    for k in range(3): ax.scatter(*X[lab == k].T, s=8, color=cols[k], alpha=0.7)
    ax.scatter(*C.T, s=160, marker="X", color=[cols[k] for k in range(3)], edgecolors=INK, lw=1.2)
    inertia = ((X - C[lab]) ** 2).sum()
    ax.set_title(["Start: 3 random centres", "After 1 round", "After 2 rounds", "Converged"][step] + f"\ninertia {inertia:.0f}", fontsize=10.5)
    ax.grid(False); ax.set_aspect("equal")
    newC = np.array([X[lab == k].mean(0) for k in range(3)])
    if step == 2:
        for _ in range(50): lab = np.argmin(((X[:, None] - newC[None]) ** 2).sum(2), 1); newC = np.array([X[lab == k].mean(0) for k in range(3)])
    C = newC
save(fig, "l14-kmeans")

# shapes: kmeans vs dbscan vs gmm
Xm, ym = make_moons(400, noise=0.07, random_state=0)
Xa, ya = make_blobs(400, centers=3, random_state=170); Xa = Xa @ np.array([[0.6, -0.64], [-0.41, 0.85]])
fig, axs = plt.subplots(2, 3, figsize=(11.5, 7))
pal = np.array([BLUE, ORANGE, TEAL, PURPLE, PINK, GOLD])
for row, (D, k, eps) in enumerate(((Xm, 2, 0.2), (Xa, 3, 0.5))):
    labs = [KMeans(k, n_init=10, random_state=0).fit_predict(D), DBSCAN(eps=eps, min_samples=8).fit_predict(D),
            GaussianMixture(k, covariance_type="full", random_state=0).fit(D).predict(D)]
    for ax, lab, name in zip(axs[row], labs, ("k-means", "DBSCAN", "Gaussian mixture")):
        c = np.where(lab < 0, GREY, pal[np.clip(lab, 0, 5)])
        ax.scatter(*D.T, s=7, c=c); ax.set_title(name, fontsize=11); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
        print(row, name, np.unique(lab, return_counts=True))
fig.text(0.5, 0.005, "Grey points: DBSCAN calls them noise", ha="center", fontsize=9.5)
save(fig, "l14-shapes")

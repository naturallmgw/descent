import numpy as np, matplotlib.pyplot as plt
from style import *
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EmpiricalCovariance

rng = np.random.default_rng(0)
A = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 300)
B = rng.normal([4, 3.5], 0.25, (60, 2))
O = np.array([[-3.2, 2.5], [3.5, -2.5], [3.0, 3.0], [5.6, 1.4], [-1.0, -3.4], [1.8, 4.6]])
X = np.vstack([A, B, O])
xx, yy = np.meshgrid(np.linspace(-4.5, 6.5, 250), np.linspace(-4.5, 5.5, 250)); G = np.c_[xx.ravel(), yy.ravel()]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
maha = EmpiricalCovariance().fit(X); s1 = -maha.mahalanobis(G); s1x = -maha.mahalanobis(X)
iso = IsolationForest(n_estimators=300, random_state=0).fit(X); s2 = iso.score_samples(G); s2x = iso.score_samples(X)
lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X); s3 = lof.score_samples(G); s3x = lof.score_samples(X)
for ax, sg, sx, name in zip(axs, (s1, s2, s3), (s1x, s2x, s3x), ("One Gaussian (Mahalanobis distance)", "Isolation forest", "Local outlier factor")):
    ax.contourf(xx, yy, sg.reshape(xx.shape), levels=12, cmap="Blues", alpha=0.55)
    thr = np.sort(sx)[11]                           # flag the 12 lowest scores
    ax.contour(xx, yy, sg.reshape(xx.shape), levels=[thr], colors=[ORANGE], linewidths=1.8)
    flag = sx <= thr
    ax.scatter(*X[~flag].T, s=7, color=INK, alpha=0.55); ax.scatter(*X[flag].T, s=50, facecolors="none", edgecolors=ORANGE, lw=1.6)
    ax.scatter(*O.T, s=18, marker="x", color=PINK, lw=1.6)
    hit = sum(any(np.allclose(o, x) for x in X[flag]) for o in O)
    ax.set_title(f"{name}\nfinds {hit} of the 6 planted outliers", fontsize=10.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    print(name, hit)
save(fig, "l16-methods")

# isolation path lengths
rng = np.random.default_rng(3)
P = rng.normal(0, 1, (200, 2)); out = np.array([3.4, 2.6]); P = np.vstack([P, out]); inl = P[np.argmin(np.linalg.norm(P[:-1], axis=1))]
def isolate(P, target, rng):
    lo, hi = P.min(0) - 0.01, P.max(0) + 0.01; pts = P; cuts = []
    while len(pts) > 1:
        f = rng.integers(2); t = rng.uniform(pts[:, f].min(), pts[:, f].max())
        cuts.append((f, t, lo.copy(), hi.copy()))
        if target[f] <= t: pts = pts[pts[:, f] <= t]; hi[f] = t
        else: pts = pts[pts[:, f] > t]; lo[f] = t
    return cuts
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))
for ax, tgt, label in zip(axs, (out, inl), ("an outlier", "a typical point")):
    cuts = isolate(P, tgt, np.random.default_rng(5))
    ax.scatter(*P.T, s=7, color=GREY); ax.scatter(*tgt, s=70, color=ORANGE, zorder=5)
    for f, t, lo, hi in cuts:
        if f == 0: ax.plot([t, t], [lo[1], hi[1]], color=BLUE, lw=0.9)
        else: ax.plot([lo[0], hi[0]], [t, t], color=BLUE, lw=0.9)
    ax.set_title(f"Isolating {label}: {len(cuts)} random cuts", fontsize=11); ax.set_aspect("equal"); ax.grid(False)
    print(label, len(cuts))
save(fig, "l16-isolation")

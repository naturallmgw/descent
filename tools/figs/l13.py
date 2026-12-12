import numpy as np, matplotlib.pyplot as plt
from style import *
from sklearn.svm import SVC
from sklearn.datasets import make_blobs, make_circles

X, y = make_blobs(80, centers=[[-1.6, -1.2], [1.6, 1.2]], cluster_std=0.95, random_state=3)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
xx, yy = np.meshgrid(np.linspace(-4.5, 4.5, 300), np.linspace(-4, 4, 300))
for a, C in zip(axs, (100, 0.05)):
    m = SVC(kernel="linear", C=C).fit(X, y)
    Z = m.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    a.contourf(xx, yy, Z > 0, levels=[-0.5, 0.5, 1.5], colors=[BLUE, ORANGE], alpha=0.08)
    a.contour(xx, yy, Z, levels=[-1, 0, 1], colors=[INK], linestyles=["--", "-", "--"], linewidths=[1, 1.8, 1])
    a.scatter(*X[y == 0].T, s=18, color=BLUE, marker="o"); a.scatter(*X[y == 1].T, s=18, color=ORANGE, marker="^")
    sv = m.support_vectors_
    a.scatter(*sv.T, s=110, facecolors="none", edgecolors=INK, lw=1.2, label=f"support vectors ({len(sv)})")
    w = np.linalg.norm(m.coef_)
    a.set_title(f"C = {C}: margin width {2 / w:.2f}", fontsize=11)
    a.legend(fontsize=9, loc="lower right"); a.set_xlim(-4.5, 4.5); a.set_ylim(-4, 4); a.set_aspect("equal"); a.grid(False)
    print(C, len(sv), 2 / w, m.score(X, y))
save(fig, "l13-margin")

Xr, yr = make_circles(300, factor=0.4, noise=0.1, random_state=0)
fig = plt.figure(figsize=(13.5, 4.3))
a1 = fig.add_subplot(1, 3, 1); a2 = fig.add_subplot(1, 3, 2, projection="3d"); a3 = fig.add_subplot(1, 3, 3)
for a in (a1,):
    a.scatter(*Xr[yr == 0].T, s=10, color=BLUE); a.scatter(*Xr[yr == 1].T, s=10, color=ORANGE, marker="^")
    a.set_aspect("equal"); a.set_title("No straight line separates them", fontsize=11); a.grid(False)
z = (Xr ** 2).sum(1)
a2.scatter(Xr[yr == 0, 0], Xr[yr == 0, 1], z[yr == 0], s=8, color=BLUE)
a2.scatter(Xr[yr == 1, 0], Xr[yr == 1, 1], z[yr == 1], s=8, color=ORANGE, marker="^")
gx, gy = np.meshgrid(np.linspace(-1.2, 1.2, 10), np.linspace(-1.2, 1.2, 10))
a2.plot_surface(gx, gy, np.full_like(gx, 0.5), alpha=0.18, color=GREY)
a2.set_title("Lifted by a third feature, x₁² + x₂²", fontsize=11)
a2.view_init(18, -60); a2.tick_params(labelsize=7)
m = SVC(kernel="rbf", C=1, gamma=1).fit(Xr, yr)
xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 300), np.linspace(-1.5, 1.5, 300))
Z = m.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
a3.contourf(xx, yy, Z > 0, levels=[-0.5, 0.5, 1.5], colors=[BLUE, ORANGE], alpha=0.1)
a3.contour(xx, yy, Z, levels=[0], colors=[INK], linewidths=1.8)
a3.scatter(*Xr[yr == 0].T, s=10, color=BLUE); a3.scatter(*Xr[yr == 1].T, s=10, color=ORANGE, marker="^")
a3.set_aspect("equal"); a3.set_title("An RBF-kernel SVM", fontsize=11); a3.grid(False)
print("rbf", m.score(Xr, yr), len(m.support_))
save(fig, "l13-kernel")

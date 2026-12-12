import numpy as np, matplotlib.pyplot as plt
from style import *

# Eigenvectors: directions that only stretch
A = np.array([[2.0, 1.0], [1.0, 2.0]])
th = np.linspace(0, 2*np.pi, 200); circ = np.stack([np.cos(th), np.sin(th)])
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, M, title in ((axs[0], np.eye(2), "Before: the unit circle"), (axs[1], A, "After A = [[2, 1], [1, 2]]")):
    p = M @ circ; ax.plot(p[0], p[1], color=GREY, lw=1.6)
    e1, e2 = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
    o = np.array([1.0, 0.0])
    for v, c, lab in ((e1, ORANGE, "eigenvector, λ = 3"), (e2, BLUE, "eigenvector, λ = 1"), (o, PINK, "ordinary vector")):
        w = M @ v
        ax.arrow(0, 0, *w, color=c, width=0.05, length_includes_head=True, zorder=5, label=lab)
    for s in (-1, 1):
        ax.plot([-3.2*s, 3.2*s], [-3.2*s, 3.2*s], color=ORANGE, lw=0.8, ls=":", alpha=0.8)
        ax.plot([-3.2*s, 3.2*s], [3.2*s, -3.2*s], color=BLUE, lw=0.8, ls=":", alpha=0.8)
    ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3); ax.set_aspect("equal"); ax.set_title(title, fontsize=12)
axs[1].text(1.6, 2.55, "×3", color=ORANGE, fontsize=13); axs[1].text(0.85, -0.95, "×1", color=BLUE, fontsize=13)
axs[1].text(2.05, 0.75, "turned", color=PINK, fontsize=11)
axs[0].legend(loc="lower left", fontsize=9.5, frameon=False)
save(fig, "m3-eig")

# SVD: rotate, stretch, rotate
M = np.array([[2.0, 1.2], [0.4, 1.4]])
U, S, Vt = np.linalg.svd(M)
for i in range(2):
    if Vt[i].sum() < 0: Vt[i] *= -1; U[:, i] *= -1
steps = [("Start", np.eye(2)), ("1. Rotate by Vᵀ", Vt), ("2. Stretch by Σ", np.diag(S) @ Vt), ("3. Rotate by U (= A)", U @ np.diag(S) @ Vt)]
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, (name, T) in zip(axs, steps):
    p = T @ circ; ax.fill(p[0], p[1], color=TEAL, alpha=0.15); ax.plot(p[0], p[1], color=TEAL, lw=1.6)
    ax.arrow(0, 0, *(T @ Vt[0]), color=ORANGE, width=0.05, length_includes_head=True, zorder=5)
    ax.arrow(0, 0, *(T @ Vt[1]), color=BLUE, width=0.05, length_includes_head=True, zorder=5)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal"); ax.set_title(name, fontsize=12)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
axs[2].text(-2.8, -2.7, f"σ₁ = {S[0]:.2f}, σ₂ = {S[1]:.2f}", fontsize=10)
save(fig, "m3-svd")
print("A =", M, "S =", S.round(3))

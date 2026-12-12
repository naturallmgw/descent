import numpy as np, matplotlib.pyplot as plt
from style import *

# Four matrices bending the same grid
mats = [("Identity", np.eye(2)), ("Scale x by 2", np.array([[2, 0], [0, 1]])),
        ("Rotate 45°", np.array([[np.cos(np.pi/4), -np.sin(np.pi/4)], [np.sin(np.pi/4), np.cos(np.pi/4)]])),
        ("Shear", np.array([[1, 1], [0, 1]]))]
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
t = np.linspace(-2, 2, 41)
for ax, (name, A) in zip(axs, mats):
    for k in np.arange(-2, 2.01, 0.5):
        for line in (np.stack([t, np.full_like(t, k)]), np.stack([np.full_like(t, k), t])):
            p = A @ line
            ax.plot(p[0], p[1], color=GREY, lw=0.8, alpha=0.7)
    ax.arrow(0, 0, *A[:, 0], color=ORANGE, width=0.04, length_includes_head=True, zorder=5)
    ax.arrow(0, 0, *A[:, 1], color=BLUE, width=0.04, length_includes_head=True, zorder=5)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal"); ax.grid(False)
    ax.set_title(name + "\n" + f"[[{A[0,0]:.2g}, {A[0,1]:.2g}], [{A[1,0]:.2g}, {A[1,1]:.2g}]]", fontsize=11)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
save(fig, "m1-grid")

# Dot product as projection
fig, ax = plt.subplots(figsize=(5.2, 4))
a, b = np.array([3, 4]), np.array([4, 1])
proj = (a @ b) / (b @ b) * b
ax.arrow(0, 0, *a, color=ORANGE, width=0.06, length_includes_head=True)
ax.arrow(0, 0, *b, color=BLUE, width=0.06, length_includes_head=True)
ax.plot([a[0], proj[0]], [a[1], proj[1]], ls="--", color=GREY, lw=1.5)
ax.plot([0, proj[0]], [0, proj[1]], color=TEAL, lw=5, alpha=0.6, solid_capstyle="butt")
ax.text(2.6, 4.1, "a = (3, 4)", color=ORANGE, fontsize=12); ax.text(4.1, 0.6, "b = (4, 1)", color=BLUE, fontsize=12)
ax.text(1.3, -0.35, "projection of a on b", color=TEAL, fontsize=10.5, rotation=14)
ang = np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
ax.text(0.55, 0.55, f"θ ≈ {ang:.0f}°", fontsize=11)
ax.set_xlim(-0.5, 5); ax.set_ylim(-0.8, 4.8); ax.set_aspect("equal")
save(fig, "m1-dot")

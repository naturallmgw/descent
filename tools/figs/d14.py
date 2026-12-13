from style import *
# Lesson D14 figure: the VAE's computation (encoder, reparameterisation, decoder, two loss terms);
# codes of a plain autoencoder versus a VAE.
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Circle

fig = plt.figure(figsize=(13, 5.0))
a1 = fig.add_axes([0.0, 0.0, 0.56, 1.0]); a2 = fig.add_axes([0.6, 0.08, 0.18, 0.78]); a3 = fig.add_axes([0.81, 0.08, 0.18, 0.78])
a1.set_aspect("equal"); a1.axis("off")
def box(a, x, y, w, h, col, text, fs=10, alpha=0.3):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03,rounding_size=0.1", facecolor=col, alpha=alpha, edgecolor=col, lw=1.4))
    a.text(x, y, text, ha="center", va="center", fontsize=fs)
def arr(a, p, q, col=INK, lw=1.3):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=11, color=col, lw=lw))

a1.text(4.6, 4.1, "A variational autoencoder", ha="center", fontsize=11, fontweight="bold")
box(a1, 0.3, 2.2, 0.9, 0.9, GREY, "x", fs=13)
a1.add_patch(plt.Polygon([[1.1, 3.1], [2.6, 2.6], [2.6, 1.8], [1.1, 1.3]], facecolor=BLUE, alpha=0.3, edgecolor=BLUE, lw=1.4))
a1.text(1.85, 2.2, "encoder", ha="center", va="center", fontsize=10)
box(a1, 3.3, 2.75, 0.8, 0.5, BLUE, "μ", fs=12, alpha=0.4); box(a1, 3.3, 1.65, 0.8, 0.5, BLUE, "σ", fs=12, alpha=0.4)
box(a1, 4.7, 0.55, 1.0, 0.5, ORANGE, "ε ~ N(0, I)", fs=9.5, alpha=0.4)
box(a1, 4.7, 2.2, 1.5, 0.6, PURPLE, "z = μ + σ ⊙ ε", fs=10.5, alpha=0.4)
a1.add_patch(plt.Polygon([[5.8, 2.6], [7.3, 3.1], [7.3, 1.3], [5.8, 1.8]], facecolor=TEAL, alpha=0.3, edgecolor=TEAL, lw=1.4))
a1.text(6.55, 2.2, "decoder", ha="center", va="center", fontsize=10)
box(a1, 8.1, 2.2, 0.9, 0.9, GREY, "x̂", fs=13)
arr(a1, (0.78, 2.2), (1.08, 2.2)); arr(a1, (2.62, 2.5), (2.88, 2.7)); arr(a1, (2.62, 1.9), (2.88, 1.7))
arr(a1, (3.72, 2.7), (3.95, 2.4)); arr(a1, (3.72, 1.7), (3.95, 2.0)); arr(a1, (4.7, 0.82), (4.7, 1.88), col=ORANGE)
arr(a1, (5.47, 2.2), (5.78, 2.2)); arr(a1, (7.32, 2.2), (7.62, 2.2))
a1.text(8.1, 3.15, "reconstruction loss\n−log p(x | z)", ha="center", fontsize=9.5, color=TEAL)
a1.text(3.3, 3.55, "KL( N(μ, σ²) ‖ N(0, I) )", ha="center", fontsize=9.5, color=BLUE)
a1.text(4.6, -0.35, "the randomness enters from outside, so gradients flow through μ and σ", ha="center", fontsize=9, color=GREY)
a1.text(4.6, -0.8, "plain autoencoder: σ = 0 and no KL term", ha="center", fontsize=9, color=GREY)
a1.set_xlim(-0.4, 8.7); a1.set_ylim(-1.1, 5.0)

r = np.random.default_rng(4)
ae_c = np.array([[-6, 3], [-2, 5.5], [3, 4], [7, 2], [-5, -2], [0, 0.5], [4, -1], [-1, -4], [6, -5], [1.5, 7]])
for i, c in enumerate(ae_c):                                     # plain AE: clusters at arbitrary places, shapes and scales
    pts = c + r.normal(0, 1, (25, 2)) @ (r.normal(0, 0.5, (2, 2)) * (0.4 + i % 3 * 0.3))
    a2.scatter(pts[:, 0], pts[:, 1], s=6, color=CYCLE[i % 6])
a2.set_xlim(-9, 10); a2.set_ylim(-9, 10); a2.set_aspect("equal")
a2.set_title("Autoencoder codes", fontsize=11); a2.set_xticks([]); a2.set_yticks([])
a2.text(0.5, -0.08, "anywhere, any scale, with gaps", transform=a2.transAxes, ha="center", fontsize=9, color=GREY)
a3.add_patch(Circle((0, 0), 2, facecolor="none", edgecolor=GREY, lw=1.2, ls="--"))
ang = np.linspace(0, 2 * np.pi, 10, endpoint=False)
vc = np.c_[np.cos(ang), np.sin(ang)] * np.array([1.2, 1.0])[None] * (0.7 + 0.5 * (np.arange(10) % 2))[:, None]
for i, c in enumerate(vc):
    for _ in range(4):
        m = c + r.normal(0, 0.18, 2)
        a3.add_patch(Ellipse(m, 0.55, 0.55, facecolor=CYCLE[i % 6], alpha=0.35, edgecolor="none"))
a3.set_xlim(-2.6, 2.6); a3.set_ylim(-2.6, 2.6); a3.set_aspect("equal"); a3.set_xticks([]); a3.set_yticks([])
a3.set_title("VAE codes", fontsize=11)
a3.text(0.5, -0.08, "fuzzy, packed inside N(0, I)", transform=a3.transAxes, ha="center", fontsize=9, color=GREY)
save(fig, "d14-vae")

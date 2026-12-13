from style import *
# Lesson D15 figure: the GAN game (generator, discriminator, real and fake data);
# three stages of the game in 1D: data density, generator density and the discriminator's output.
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import norm

fig = plt.figure(figsize=(13, 4.8))
a1 = fig.add_axes([0.0, 0.0, 0.5, 1.0]); a1.set_aspect("equal"); a1.axis("off")
axs = [fig.add_axes([0.53 + i * 0.16, 0.16, 0.145, 0.66]) for i in range(3)]
def box(a, x, y, w, h, col, text, fs=10, alpha=0.3):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03,rounding_size=0.1", facecolor=col, alpha=alpha, edgecolor=col, lw=1.4))
    a.text(x, y, text, ha="center", va="center", fontsize=fs)
def arr(a, p, q, col=INK, lw=1.3, ls="-"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=11, color=col, lw=lw, linestyle=ls))

a1.text(4.3, 4.3, "Two networks, one game", ha="center", fontsize=11, fontweight="bold")
box(a1, 0.4, 1.2, 1.1, 0.6, ORANGE, "z ~ N(0, I)", fs=9.5, alpha=0.4)
a1.add_patch(plt.Polygon([[1.3, 1.5], [2.9, 2.0], [2.9, 0.4], [1.3, 0.9]], facecolor=ORANGE, alpha=0.3, edgecolor=ORANGE, lw=1.4))
a1.text(2.1, 1.2, "generator\nG", ha="center", va="center", fontsize=10)
box(a1, 3.8, 1.2, 1.2, 0.7, ORANGE, "fake  G(z)", fs=10, alpha=0.25)
box(a1, 3.8, 3.1, 1.2, 0.7, BLUE, "real  x", fs=10, alpha=0.25)
a1.text(3.8, 3.75, "training data", ha="center", fontsize=9, color=GREY)
a1.add_patch(plt.Polygon([[5.2, 3.0], [6.8, 2.6], [6.8, 1.7], [5.2, 1.3]], facecolor=PURPLE, alpha=0.3, edgecolor=PURPLE, lw=1.4))
a1.text(6.0, 2.15, "discriminator\nD", ha="center", va="center", fontsize=10)
box(a1, 7.85, 2.15, 1.3, 0.6, GREY, "P(real)", fs=10)
arr(a1, (0.97, 1.2), (1.28, 1.2)); arr(a1, (2.92, 1.2), (3.18, 1.2))
arr(a1, (4.42, 1.3), (5.18, 1.75)); arr(a1, (4.42, 3.0), (5.18, 2.6)); arr(a1, (6.82, 2.15), (7.18, 2.15))
a1.text(6.0, 3.7, "D wants: real → 1, fake → 0", ha="center", fontsize=9.5, color=PURPLE)
a1.text(4.3, -0.05, "G wants: D(fake) → 1", ha="center", fontsize=9.5, color=ORANGE)
arr(a1, (7.85, 1.8), (2.3, 0.15), col=ORANGE, lw=1.1, ls="--")
a1.text(5.9, 0.25, "G's gradient comes back through D", ha="center", fontsize=8.5, color=ORANGE, rotation=12)
a1.text(4.3, -0.65, "min over G, max over D of  E[log D(x)] + E[log(1 − D(G(z)))]", ha="center", fontsize=9.5, color=INK)
a1.set_xlim(-0.4, 8.7); a1.set_ylim(-1.0, 4.6)

x = np.linspace(-4, 5, 400); pd = norm.pdf(x, 0, 0.8)
for a, (mg, sg, title) in zip(axs, [(2.6, 0.9, "early: G is far off"), (1.1, 0.9, "G moves towards the data"), (0.0, 0.8, "equilibrium: p_g = p_data")]):
    pg = norm.pdf(x, mg, sg); dstar = pd / (pd + pg + 1e-12)
    a.fill_between(x, pd, color=BLUE, alpha=0.25, lw=0); a.plot(x, pd, color=BLUE, lw=1.5, label="p_data")
    a.plot(x, pg, color=ORANGE, lw=1.8, label="p_g")
    a.plot(x, dstar * 0.55, color=PURPLE, lw=1.4, ls="--", label="D*(x)")
    a.set_ylim(0, 0.62); a.set_xticks([]); a.set_yticks([]); a.set_title(title, fontsize=9.5)
    for s in ("top", "right"): a.spines[s].set_visible(False)
axs[2].legend(fontsize=8, frameon=False, loc="upper left")
fig.text(0.77, 0.06, "dashed: the best discriminator, p_data / (p_data + p_g), which is ½ everywhere at the end", ha="center", fontsize=8.5, color=GREY)
save(fig, "d15-gan")

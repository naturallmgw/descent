import numpy as np, matplotlib.pyplot as plt
from scipy import stats
from style import *

fig, axs = plt.subplots(2, 3, figsize=(13, 6.2))
ax = axs[0, 0]; ax.bar([0, 1], [0.3, 0.7], color=BLUE, width=0.5); ax.set_xticks([0, 1]); ax.set_title("Bernoulli(p = 0.7)\none yes/no trial", fontsize=10.5)
ax = axs[0, 1]; k = np.arange(0, 11); ax.bar(k, stats.binom.pmf(k, 10, 0.5), color=ORANGE); ax.set_title("Binomial(n = 10, p = 0.5)\nheads in 10 tosses", fontsize=10.5)
ax = axs[0, 2]; k = np.arange(0, 15); ax.bar(k, stats.poisson.pmf(k, 4), color=PURPLE); ax.set_title("Poisson(λ = 4)\nevents per hour, on average 4", fontsize=10.5)
ax = axs[1, 0]; x = np.linspace(-0.5, 1.5, 400); ax.fill_between(x, stats.uniform.pdf(x), color=TEAL, alpha=0.4); ax.plot(x, stats.uniform.pdf(x), color=TEAL); ax.set_title("Uniform(0, 1)\nevery value equally likely", fontsize=10.5)
ax = axs[1, 1]; x = np.linspace(-4, 4, 400)
for s, c in ((1, BLUE), (0.5, PINK), (2, GOLD)):
    ax.plot(x, stats.norm.pdf(x, 0, s), color=c, lw=2, label=f"σ = {s}")
ax.legend(frameon=False, fontsize=9); ax.set_title("Gaussian(μ = 0, σ)\nthe bell curve", fontsize=10.5)
ax = axs[1, 2]; x = np.linspace(0, 5, 400); ax.fill_between(x, stats.expon.pdf(x), color=GOLD, alpha=0.35); ax.plot(x, stats.expon.pdf(x), color=GOLD); ax.set_title("Exponential(rate 1)\nwaiting time until the next event", fontsize=10.5)
fig.tight_layout()
save(fig, "m8-gallery")

rng = np.random.default_rng(1)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
X, Y = np.meshgrid(np.linspace(-3.5, 3.5, 200), np.linspace(-3.5, 3.5, 200))
for ax, (cov, title) in zip(axs, (([[1, 0], [0, 1]], "independent, equal spread"), ([[2.5, 0], [0, 0.4]], "independent, different spreads"), ([[1, 0.8], [0.8, 1]], "correlated: ρ = 0.8"))):
    rv = stats.multivariate_normal([0, 0], cov)
    pts = rv.rvs(400, random_state=rng)
    ax.scatter(pts[:, 0], pts[:, 1], s=6, color=BLUE, alpha=0.45)
    ax.contour(X, Y, rv.pdf(np.dstack([X, Y])), levels=5, colors=ORANGE, linewidths=1.4)
    ax.set_aspect("equal"); ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5)
    ax.set_title(f"Σ = {np.array(cov).tolist()}\n{title}", fontsize=10.5)
save(fig, "m8-mvn")

fig, axs = plt.subplots(1, 4, figsize=(13, 3.3), sharey=False)
for ax, n in zip(axs, (1, 2, 5, 30)):
    means = rng.exponential(1, size=(40000, n)).mean(axis=1)
    ax.hist(means, bins=60, density=True, color=PURPLE, alpha=0.55)
    x = np.linspace(means.min(), means.max(), 300)
    if n > 1: ax.plot(x, stats.norm.pdf(x, 1, 1 / np.sqrt(n)), color=ORANGE, lw=2)
    ax.set_title(f"average of {n} draw{'s' if n > 1 else ''}", fontsize=10.5)
    ax.set_yticks([])
fig.suptitle("Averages of a lopsided distribution turn into a bell curve (orange: the Gaussian the CLT predicts)", fontsize=11)
fig.tight_layout()
save(fig, "m8-clt")

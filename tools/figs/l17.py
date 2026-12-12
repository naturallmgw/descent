import numpy as np, matplotlib.pyplot as plt
from style import *
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel

# grid vs random when one setting matters
f_imp = lambda a: np.exp(-((a - 0.62) / 0.12) ** 2)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 5))
g = np.array([0.15, 0.5, 0.85]); G = np.array([(a, b) for a in g for b in g])
R = np.random.default_rng(3).uniform(0.03, 0.97, (9, 2))
aa = np.linspace(0, 1, 300)
for ax, P, name in zip(axs, (G, R), ("Grid: 9 trials, 3 values of the setting that matters", "Random: 9 trials, 9 values of it")):
    ax.scatter(*P.T, s=60, color=BLUE, zorder=3)
    ax.plot(aa, -0.4 + 0.3 * f_imp(aa), color=ORANGE, lw=2)
    for x0 in np.unique(P[:, 0].round(3)): ax.plot([x0, x0], [-0.4 + 0.3 * f_imp(x0), P[:, 1][np.isclose(P[:, 0].round(3), x0)].max()], color=BLUE, lw=0.8, ls=":")
    best = P[:, 0][np.argmax(f_imp(P[:, 0]))]
    ax.set_title(name + f"\nbest score found {f_imp(best):.2f} of 1.00", fontsize=10.5)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.42, 1.02); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("important setting (score curve in orange)"); ax.set_ylabel("unimportant setting (flat)")
    print(name, f_imp(best))
save(fig, "l17-grid-random")

# Bayesian optimisation in 1D
obj = lambda x: np.sin(3 * x) * 0.6 + 0.4 * np.cos(7 * x + 1) + 0.15 * x
xs = np.linspace(0, 3, 400)
rng = np.random.default_rng(1); X = list(rng.uniform(0, 3, 3)); Y = [obj(x) for x in X]
fig, axs = plt.subplots(2, 3, figsize=(13, 5.6), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)
for step in range(3):
    for _ in range([0, 2, 3][step]):
        gp = GaussianProcessRegressor(ConstantKernel(1) * Matern(0.5, nu=2.5), alpha=1e-6, normalize_y=True).fit(np.array(X)[:, None], Y)
        m, sd = gp.predict(xs[:, None], return_std=True); best = max(Y)
        z = (m - best - 0.01) / np.maximum(sd, 1e-9); ei = (m - best - 0.01) * norm.cdf(z) + sd * norm.pdf(z)
        X.append(xs[np.argmax(ei)]); Y.append(obj(X[-1]))
    gp = GaussianProcessRegressor(ConstantKernel(1) * Matern(0.5, nu=2.5), alpha=1e-6, normalize_y=True).fit(np.array(X)[:, None], Y)
    m, sd = gp.predict(xs[:, None], return_std=True); best = max(Y)
    z = (m - best - 0.01) / np.maximum(sd, 1e-9); ei = (m - best - 0.01) * norm.cdf(z) + sd * norm.pdf(z)
    a, b = axs[0, step], axs[1, step]
    a.plot(xs, obj(xs), color=GREY, ls="--", lw=1.3, label="true score (unknown)")
    a.plot(xs, m, color=BLUE, label="surrogate's guess"); a.fill_between(xs, m - 2 * sd, m + 2 * sd, color=BLUE, alpha=0.15, label="its uncertainty")
    a.scatter(X, Y, color=INK, s=25, zorder=4, label="trials so far")
    nxt = xs[np.argmax(ei)]; a.axvline(nxt, color=ORANGE, lw=1.4)
    b.plot(xs, ei, color=ORANGE); b.axvline(nxt, color=ORANGE, lw=1.4); b.set_yticks([])
    a.set_title(f"After {len(X)} trials: best so far {best:.2f}", fontsize=10.5, pad=4)
    if step == 0: fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 1.04)); b.set_ylabel("expected\nimprovement", fontsize=9)
    b.set_xlabel("hyperparameter")
print("true max", obj(xs).max(), "found", max(Y), len(X))
save(fig, "l17-bayes")

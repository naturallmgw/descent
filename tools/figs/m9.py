import numpy as np, matplotlib.pyplot as plt
from scipy import stats
from style import *

# MLE and MAP for a coin: 7 heads in 10
th = np.linspace(0, 1, 501)
lik = th**7 * (1 - th)**3
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
ax = axs[0]
ax.plot(th, lik, color=BLUE)
ax.axvline(0.7, color=ORANGE, ls="--", lw=1.6)
ax.text(0.03, lik.max() * 0.82, "dashed: the MLE,\nθ = 0.7", color=ORANGE, fontsize=10.5)
ax.set_xlabel("θ, the chance of heads"); ax.set_ylabel("likelihood")
ax.set_title("Likelihood of 7 heads in 10 tosses")
ax = axs[1]
prior = stats.beta(5, 5).pdf(th); post = stats.beta(12, 8).pdf(th)
ax.plot(th, prior, color=GREY, label="prior: Beta(5, 5), 'probably fair'")
ax.plot(th, lik / np.trapezoid(lik, th), color=BLUE, label="likelihood (scaled)")
ax.plot(th, post, color=PURPLE, label="posterior: Beta(12, 8)")
ax.axvline(11 / 18, color=PURPLE, ls="--", lw=1.4)
ax.text(0.02, 3.55, "dashed: the MAP\nestimate, θ = 0.611", color=PURPLE, fontsize=10.5)
ax.set_xlabel("θ"); ax.set_ylabel("density"); ax.set_ylim(0, 4.3)
ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3)
ax.set_title("A prior pulls the estimate towards 0.5")
fig.tight_layout()
save(fig, "m9-mle")

# 50 confidence intervals
rng = np.random.default_rng(int(__import__("os").environ.get("CI_SEED", 6)))
fig, ax = plt.subplots(figsize=(11, 3.8))
miss = 0
for i in range(50):
    s = rng.normal(10, 2, 20)
    m, se = s.mean(), s.std(ddof=1) / np.sqrt(20)
    t = stats.t.ppf(0.975, 19)
    lo, hi = m - t * se, m + t * se
    ok = lo <= 10 <= hi
    miss += not ok
    ax.plot([i, i], [lo, hi], color=BLUE if ok else ORANGE, lw=2.6 if not ok else 1.8)
    ax.plot(i, m, "o", color=BLUE if ok else ORANGE, ms=3.5)
ax.axhline(10, color=INK, lw=1.2)
ax.text(50.5, 10, "true mean", va="center", fontsize=10)
ax.set_xlim(-1, 56); ax.set_xticks([]); ax.set_ylabel("estimate of the mean")
ax.set_title(f"50 samples, 50 intervals at 95%: {50 - miss} contain the true mean, {miss} miss it (orange)")
save(fig, "m9-ci")
print("ci misses", miss)

# permutation null distribution
a = rng.normal(5.0, 1.0, 25); b = rng.normal(5.6, 1.0, 25)
obs = b.mean() - a.mean(); both = np.r_[a, b]
null = np.empty(10000)
for i in range(10000):
    p = rng.permutation(both); null[i] = p[25:].mean() - p[:25].mean()
pval = np.mean(np.abs(null) >= abs(obs))
fig, ax = plt.subplots(figsize=(9, 3.6))
cnt, edges, patches = ax.hist(null, bins=60, color=GREY, alpha=0.7)
for pa, e in zip(patches, edges[:-1]):
    if abs(e + (edges[1] - edges[0]) / 2) >= abs(obs): pa.set_facecolor(ORANGE); pa.set_alpha(0.9)
ax.axvline(obs, color=ORANGE, lw=2)
ax.text(obs + 0.03, cnt.max() * 0.85, f"observed\ndifference {obs:.2f}", color=ORANGE, fontsize=10.5)
ax.set_xlabel("difference in means if the labels were shuffled"); ax.set_yticks([])
ax.set_title(f"If there were no real difference: the orange tails are the p-value, {pval:.3f}")
save(fig, "m9-test")
print("obs", obs, "p", pval)

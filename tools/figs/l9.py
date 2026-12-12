import numpy as np, matplotlib.pyplot as plt
from style import *
from scipy.stats import norm

# Bayes update for one email containing "prize"
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=False)
cls = ["not spam", "spam"]; cols = [BLUE, ORANGE]
prior = np.array([0.8, 0.2]); like = np.array([0.01, 0.20])
joint = prior * like; post = joint / joint.sum()
for ax, vals, title, fmt in ((axes[0], prior, "prior  P(class)", "{:.0%}"),
                             (axes[1], like, "likelihood  P('prize' | class)", "{:.0%}"),
                             (axes[2], post, "posterior  P(class | 'prize')", "{:.0%}")):
    b = ax.bar(cls, vals, color=cols, alpha=0.8, width=0.6)
    for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width() / 2, v + 0.02 * max(vals) / 0.8, fmt.format(v), ha="center", fontsize=10)
    ax.set_title(title, fontsize=10.5); ax.set_ylim(0, max(vals) * 1.25); ax.grid(axis="x", visible=False)
fig.text(0.36, 0.5, "×", fontsize=22, ha="center"); fig.text(0.655, 0.5, "→", fontsize=22, ha="center")
fig.subplots_adjust(wspace=0.45)
save(fig, "l9-update"); print(post)

# Gaussian NB in one dimension
x = np.linspace(2, 9, 500)
m0, s0, m1, s1, p0, p1 = 4.3, 0.6, 6.0, 0.8, 0.6, 0.4
l0, l1 = p0 * norm.pdf(x, m0, s0), p1 * norm.pdf(x, m1, s1)
post1 = l1 / (l0 + l1)
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.fill_between(x, l0, color=BLUE, alpha=0.25); ax.plot(x, l0, color=BLUE, label="P(class A) · p(x | A)")
ax.fill_between(x, l1, color=ORANGE, alpha=0.25); ax.plot(x, l1, color=ORANGE, label="P(class B) · p(x | B)")
ax2 = ax.twinx(); ax2.plot(x, post1, color=PURPLE, ls="--", lw=2, label="P(B | x)"); ax2.set_ylim(0, 1.35); ax2.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax2.set_ylabel("P(B | x)", color=PURPLE); ax2.grid(False)
xb = x[np.argmin(np.abs(post1 - 0.5))]; ax.axvline(xb, color=GREY, lw=1.2); ax.set_ylim(0, 0.56); ax.text(xb - 0.08, 0.44, f"boundary\nx = {xb:.2f}", fontsize=9.5, ha="right")
ax.set_xlabel("feature x (e.g. petal length)"); ax.set_ylabel("prior × likelihood")
h1, l_1 = ax.get_legend_handles_labels(); h2, l_2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l_1 + l_2, fontsize=9, loc="upper left", ncol=3)
for sp in ("right",): ax2.spines[sp].set_visible(True)
save(fig, "l9-gaussian"); print(xb)

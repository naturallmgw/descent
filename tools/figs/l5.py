import numpy as np, matplotlib.pyplot as plt
from scipy import stats
from style import *

fig, ax = plt.subplots(figsize=(9, 4.3)); ax.axis("off"); ax.grid(False)
ax.set_xlim(0, 10); ax.set_ylim(0, 5.2)
cells = [((2.6, 2.4), TEAL, "True positive (TP)", "sick, flagged sick"), ((5.1, 2.4), PINK, "False negative (FN)", "sick, told healthy"),
         ((2.6, 0.2), GOLD, "False positive (FP)", "healthy, flagged sick"), ((5.1, 0.2), BLUE, "True negative (TN)", "healthy, told healthy")]
for (x, y), c, t1, t2 in cells:
    ax.add_patch(plt.Rectangle((x, y), 2.4, 2.1, color=c, alpha=0.25, lw=0))
    ax.text(x + 1.2, y + 1.25, t1, ha="center", fontsize=10.5, weight="bold"); ax.text(x + 1.2, y + 0.7, t2, ha="center", fontsize=9.5)
ax.text(3.8, 4.75, "predicted: sick", ha="center", fontsize=10.5); ax.text(6.3, 4.75, "predicted: healthy", ha="center", fontsize=10.5)
ax.text(2.45, 3.45, "actually\nsick", ha="right", va="center", fontsize=10.5); ax.text(2.45, 1.25, "actually\nhealthy", ha="right", va="center", fontsize=10.5)
ax.text(7.75, 3.9, "Recall (sensitivity)\n= TP / (TP + FN)\nof the sick, how many\ndid we catch?", fontsize=9.5, va="top")
ax.text(7.75, 1.85, "Specificity\n= TN / (TN + FP)\nof the healthy, how many\ndid we clear?", fontsize=9.5, va="top")
ax.text(0.0, 5.15, "Precision = TP / (TP + FP):\nof those flagged,\nhow many are sick?", fontsize=9.5, va="top")
save(fig, "l5-confusion")

rng = np.random.default_rng(0)
neg = rng.normal(0, 1, 2000); pos = rng.normal(1.6, 1, 2000)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axs[0]; xs = np.linspace(-4, 5.5, 400); t = 1.0
ax.plot(xs, stats.norm.pdf(xs, 0, 1), color=BLUE, label="healthy")
ax.plot(xs, stats.norm.pdf(xs, 1.6, 1), color=ORANGE, label="sick")
ax.fill_between(xs[xs > t], stats.norm.pdf(xs[xs > t], 0, 1), color=GOLD, alpha=0.45, label="false positives")
ax.fill_between(xs[xs < t], stats.norm.pdf(xs[xs < t], 1.6, 1), color=PINK, alpha=0.45, label="false negatives")
ax.axvline(t, color=INK, lw=1.8); ax.text(t + 0.1, 0.41, "threshold", fontsize=10)
ax.set_xlabel("model score"); ax.set_yticks([]); ax.legend(fontsize=8.5, loc="upper left"); ax.set_ylim(0, 0.46)
ax.set_title("Moving the threshold trades one error for the other", fontsize=11)
ax = axs[1]
th = np.linspace(-5, 7, 500)
tpr = stats.norm.sf(th, 1.6, 1); fpr = stats.norm.sf(th, 0, 1)
auc = stats.norm.cdf(1.6 / np.sqrt(2))
ax.plot(fpr, tpr, color=PURPLE, label=f"this model, AUC = {auc:.2f}")
ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="random guessing, AUC = 0.5")
ax.plot(stats.norm.sf(t, 0, 1), stats.norm.sf(t, 1.6, 1), "o", color=INK, ms=8)
ax.annotate("the threshold on the left", (stats.norm.sf(t, 0, 1), stats.norm.sf(t, 1.6, 1)), (0.35, 0.45), fontsize=9.5, arrowprops=dict(arrowstyle="->", color=INK))
ax.set_xlabel("false positive rate (1 − specificity)"); ax.set_ylabel("true positive rate (recall)")
ax.legend(fontsize=9, loc="lower right"); ax.set_aspect("equal"); ax.set_title("The ROC curve: every threshold at once", fontsize=11)
fig.tight_layout(); save(fig, "l5-roc")
print("auc", auc, stats.norm.sf(t, 0, 1), stats.norm.sf(t, 1.6, 1))

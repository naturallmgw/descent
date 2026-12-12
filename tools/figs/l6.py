import numpy as np, matplotlib.pyplot as plt
from style import *

# bias-variance decomposition by simulation: k-nearest-neighbour regression
from sklearn.neighbors import KNeighborsRegressor
rng = np.random.default_rng(0)
f = lambda x: np.sin(2 * np.pi * x); sig = 0.3
xg = np.linspace(0.05, 0.95, 60).reshape(-1, 1); ks = [40, 30, 20, 15, 10, 7, 5, 3, 2, 1]
b2, var = [], []
for k in ks:
    P = []
    for _ in range(400):
        x = rng.random((60, 1)); y = f(x[:, 0]) + rng.normal(0, sig, 60)
        P.append(KNeighborsRegressor(k).fit(x, y).predict(xg))
    P = np.array(P); b2.append(np.mean((P.mean(0) - f(xg[:, 0])) ** 2)); var.append(np.mean(P.var(0)))
b2, var = np.array(b2), np.array(var); pos = np.arange(len(ks))
fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.plot(pos, b2, "o-", color=BLUE, label="bias²")
ax.plot(pos, var, "s-", color=ORANGE, label="variance")
ax.axhline(sig ** 2, color=GREY, ls=":", label="noise (can't be removed)")
ax.plot(pos, b2 + var + sig ** 2, "^-", color=PURPLE, lw=2.6, label="expected error on new data")
k = int(np.argmin(b2 + var)); ax.axvline(k, color=GREY, ls="--", lw=1.2); ax.text(k + 0.1, 0.33, f"best: k = {ks[k]}", fontsize=10)
ax.set_xticks(pos, [str(k) for k in ks]); ax.set_ylim(0, 0.36)
ax.set_xlabel("k nearest neighbours averaged  (fewer = more flexible →)"); ax.set_ylabel("error")
ax.legend(fontsize=9.5, loc="upper left"); ax.set_title("Simple models are biased, flexible ones are jumpy", fontsize=11)
save(fig, "l6-tradeoff"); print("best k", ks[k], b2.round(4), var.round(4))

# splits diagram
fig, ax = plt.subplots(figsize=(10, 3.9)); ax.axis("off"); ax.grid(False); ax.set_xlim(0, 10.5); ax.set_ylim(0, 6.3)
ax.text(0, 5.9, "Hold-out: three sets", fontsize=11, weight="bold")
for x0, w, c, t in ((0, 6, BLUE, "training: fit the parameters"), (6, 2, ORANGE, "validation: choose"), (8, 2, PINK, "test: once, last")):
    ax.add_patch(plt.Rectangle((x0, 4.6), w - 0.05, 0.9, color=c, alpha=0.35, lw=0)); ax.text(x0 + w / 2, 5.05, t, ha="center", va="center", fontsize=9.5)
ax.text(0, 3.9, "5-fold cross-validation on the training data (the test set stays locked away)", fontsize=11, weight="bold")
for r in range(5):
    y0 = 3.05 - r * 0.62
    for k in range(5):
        c = ORANGE if k == r else BLUE
        ax.add_patch(plt.Rectangle((k * 1.6, y0), 1.55, 0.5, color=c, alpha=0.35 if k != r else 0.6, lw=0))
    ax.text(8.15, y0 + 0.25, f"fold {r + 1}: score s{r + 1}", va="center", fontsize=9.5)
ax.add_patch(plt.Rectangle((8.0 + 1.95, 0.6), 0.5, 2.95, color=PINK, alpha=0.35, lw=0))
ax.text(10.2, 2.1, "test", rotation=90, ha="center", va="center", fontsize=9.5)
ax.text(0, 0.15, "Cross-validation score = average of s1 … s5. Every example is used for validation exactly once.", fontsize=10)
save(fig, "l6-splits")

# learning curves
from sklearn.model_selection import learning_curve
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
X, y = make_moons(1500, noise=0.3, random_state=0)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, m, t in zip(axs, (LogisticRegression(), DecisionTreeClassifier(random_state=0), RandomForestClassifier(min_samples_leaf=5, random_state=0)),
                    ("High bias: a straight line", "High variance: an unlimited tree", "About right: a forest")):
    sz, tr, va = learning_curve(m, X, y, train_sizes=np.linspace(0.05, 1, 10), cv=5)
    ax.plot(sz, tr.mean(1), "o-", color=BLUE, label="training score"); ax.plot(sz, va.mean(1), "s-", color=ORANGE, label="validation score")
    ax.fill_between(sz, va.mean(1) - va.std(1), va.mean(1) + va.std(1), color=ORANGE, alpha=0.15)
    ax.set_title(t, fontsize=11); ax.set_xlabel("training examples"); ax.set_ylim(0.7, 1.02)
    print(t, tr.mean(1)[-1].round(3), va.mean(1)[-1].round(3))
axs[0].set_ylabel("accuracy"); axs[0].legend(fontsize=9, loc="lower right")
fig.tight_layout(); save(fig, "l6-curves")

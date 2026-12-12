import numpy as np, matplotlib.pyplot as plt
from style import *
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# bagging on a 1D curve
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 6, 80)); y = np.sin(x) + rng.normal(0, 0.3, 80)
g = np.linspace(0, 6, 500)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
preds = []
for b in range(200):
    i = rng.integers(0, 80, 80)
    preds.append(DecisionTreeRegressor().fit(x[i, None], y[i]).predict(g[:, None]))
preds = np.array(preds)
a1.scatter(x, y, s=10, color=GREY, zorder=3)
for k, c in zip(range(4), [BLUE, ORANGE, TEAL, PURPLE]): a1.plot(g, preds[k], color=c, lw=1.1, alpha=0.85)
a1.set_title("Four deep trees, each on a bootstrap sample", fontsize=11)
a2.scatter(x, y, s=10, color=GREY, zorder=3)
a2.plot(g, np.sin(g), color=INK, ls="--", lw=1.4, label="true curve")
a2.plot(g, preds.mean(0), color=BLUE, lw=2.2, label="average of 200 trees")
a2.set_title("Their average is much smoother", fontsize=11); a2.legend(fontsize=9, loc="lower left")
for a in (a1, a2): a.set_xlabel("x")
a1.set_ylabel("y")
save(fig, "l11-bagging")

# credit data: score vs number of trees
rng = np.random.default_rng(0); n = 3000
income = rng.lognormal(10.8, 0.45, n); debt = rng.lognormal(9.9, 0.8, n)
age = rng.integers(21, 70, n); years_job = np.minimum(rng.exponential(5, n), age - 18).round(1)
late = rng.poisson(0.6, n); lines = rng.integers(1, 12, n); cid = rng.permutation(n)
z = -1.0 + 1.6 * np.log(debt / income) + 0.8 * late - 0.07 * years_job
yv = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
X = np.c_[income, debt, age, years_job, late, lines, cid]
Xtr, Xte, ytr, yte = train_test_split(X, yv, test_size=0.3, random_state=0, stratify=yv)
ns = [1, 2, 5, 10, 20, 50, 100, 200, 400]
res = {"bagging": [], "random forest": [], "oob": []}
for m, key in ((None, "bagging"), ("sqrt", "random forest")):
    f = RandomForestClassifier(n_estimators=1, max_features=m, min_samples_leaf=5, warm_start=True, oob_score=False, random_state=0)
    for k in ns:
        f.set_params(n_estimators=k).fit(Xtr, ytr)
        res[key].append(roc_auc_score(yte, f.predict_proba(Xte)[:, 1]))
print({k: np.round(v, 3) for k, v in res.items()})
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(ns, res["bagging"], "o-", color=ORANGE, label="bagged trees (all features at each split)")
ax.plot(ns, res["random forest"], "o-", color=BLUE, label="random forest (√7 ≈ 2 features per split)")
ax.set_xscale("log"); ax.set_xlabel("number of trees"); ax.set_ylabel("test AUC"); ax.legend(fontsize=9, loc="lower right")
ax.set_title("More trees never hurt; the gain levels off", fontsize=11)
save(fig, "l11-ntrees")

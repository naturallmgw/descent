import numpy as np, pandas as pd, itertools, matplotlib.pyplot as plt
from math import factorial
from style import *
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
# the lesson's loan data and final model
r = np.random.default_rng(0); m = 4000
income = r.lognormal(10.8, 0.45, m); debt = r.lognormal(9.9, 0.8, m)
age = r.integers(21, 70, m); years_in_job = np.minimum(r.exponential(5, m), age - 18).round(1)
late_payments = r.poisson(0.6, m); credit_lines = r.integers(1, 12, m); customer_id = r.permutation(m)
z = -1.0 + 1.6 * np.log(debt / income) + 0.8 * late_payments - 0.07 * years_in_job
y = (r.random(m) < 1 / (1 + np.exp(-z))).astype(int)
X = pd.DataFrame(dict(income=income.round(-2), debt=debt.round(-2), age=age, years_in_job=years_in_job,
                      late_payments=late_payments, credit_lines=credit_lines, customer_id=customer_id))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
cols = ["income", "debt", "age", "years_in_job", "late_payments", "credit_lines"]
Xtr, Xte = Xtr[cols], Xte[cols]
model = HistGradientBoostingClassifier(max_leaf_nodes=8, learning_rate=0.05, max_iter=100, random_state=0,
                                       monotonic_cst={"income": -1, "debt": 1, "late_payments": 1}).fit(Xtr, ytr)
prob = lambda D: model.predict_proba(D)[:, 1]

fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
sample = Xte.sample(60, random_state=0)
for ax, feat, grid in ((axs[0], "debt", np.linspace(2000, 80000, 40)), (axs[1], "late_payments", np.arange(0, 6))):
    curves = []
    for g in grid:
        D = sample.copy(); D[feat] = g; curves.append(prob(D))
    curves = np.array(curves)
    ax.plot(grid, curves, color=BLUE, alpha=0.18, lw=1)
    ax.plot(grid, curves.mean(1), color=ORANGE, lw=3, label="average: partial dependence")
    ax.plot([], [], color=BLUE, alpha=0.5, lw=1, label="one applicant each: ICE")
    ax.set_xlabel(feat.replace("_", " ")); ax.set_ylabel("predicted chance of default"); ax.legend(fontsize=9.5, loc="upper left")
    print(feat, curves.mean(1)[[0, -1]].round(3))
axs[0].set_title("Debt, with everything else as it is", fontsize=11); axs[1].set_title("Late payments", fontsize=11)
save(fig, "l21-pdp")

bg = Xtr.sample(100, random_state=0)
f = lambda D: np.log(prob(D) / (1 - prob(D)))
p = prob(Xte); i = int(np.argsort(np.abs(p - 0.45))[0]); x = Xte.iloc[i]
d = len(cols); vals = {}
for size in range(d + 1):
    for S in itertools.combinations(range(d), size):
        D = bg.copy()
        for j in S: D[cols[j]] = x[cols[j]]
        vals[S] = f(D).mean()
phi = np.zeros(d)
for j in range(d):
    for S, v in vals.items():
        if j not in S: phi[j] += factorial(len(S)) * factorial(d - len(S) - 1) / factorial(d) * (vals[tuple(sorted(S + (j,)))] - v)
order = np.argsort(-np.abs(phi))
fig, ax = plt.subplots(figsize=(8.5, 4))
start = vals[()]; pos = start
for k, j in enumerate(order):
    ax.barh(k, phi[j], left=pos, color=ORANGE if phi[j] > 0 else TEAL, height=0.6)
    lab = f"{cols[j].replace('_', ' ')} = {x[cols[j]]:g}"
    ax.text(min(pos, pos + phi[j]) - 0.05, k, lab, ha="right", va="center", fontsize=10)
    ax.text(max(pos, pos + phi[j]) + 0.05, k, f"{phi[j]:+.2f}", ha="left", va="center", fontsize=10)
    pos += phi[j]
ax.axvline(start, color=GREY, ls="--", lw=1.2); ax.axvline(pos, color=INK, lw=1.2)
ax.set_yticks([]); ax.invert_yaxis(); ax.grid(axis="y")
ax.set_xlabel("log-odds of default"); ax.set_xlim(start - 2.2, pos + 1.0)
ax.set_title(f"From the average applicant ({1 / (1 + np.exp(-start)):.0%} risk) to this one ({p[i]:.0%})", fontsize=11)
save(fig, "l21-waterfall")
print(x.to_dict(), phi.round(2), start.round(2), pos.round(2), p[i].round(3))

import numpy as np, matplotlib.pyplot as plt
from style import *
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 6, 150)); y = np.sin(x) + 0.3 * np.sin(4 * x) + rng.normal(0, 0.2, 150)
g = np.linspace(0, 6, 500)
F = np.full_like(y, y.mean()); Fg = np.full_like(g, y.mean()); lr = 0.1; snaps = {}
for m in range(1, 201):
    r = y - F
    t = DecisionTreeRegressor(max_depth=2).fit(x[:, None], r)
    F += lr * t.predict(x[:, None]); Fg += lr * t.predict(g[:, None])
    if m in (1, 10, 50, 200): snaps[m] = (Fg.copy(), F.copy())
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw={"wspace": 0.32})
a = axs[0]; a.scatter(x, y, s=9, color=GREY)
for m, c in zip((1, 10, 50, 200), (PURPLE, ORANGE, TEAL, BLUE)): a.plot(g, snaps[m][0], color=c, lw=1.8, label=f"after {m} trees")
a.legend(fontsize=8, loc="lower left"); a.set_title("The model, built up tree by tree", fontsize=11); a.set_xlabel("x"); a.set_ylabel("y")
for a, m in zip(axs[1:], (10, 200)):
    res = y - snaps[m][1]
    a.scatter(x, res, s=9, color=ORANGE if m == 10 else BLUE); a.axhline(0, color=INK, lw=1)
    a.set_ylim(-1.3, 1.3); a.set_title(f"Residuals after {m} trees", fontsize=11); a.set_xlabel("x")
axs[1].set_ylabel("y − prediction")
save(fig, "l12-boost")

# learning rate and number of trees (validation)
xv = rng.uniform(0, 6, 1000); yv = np.sin(xv) + 0.3 * np.sin(4 * xv) + rng.normal(0, 0.2, 1000)
fig, ax = plt.subplots(figsize=(7, 3.6))
for lr, c in ((1.0, ORANGE), (0.3, PURPLE), (0.1, BLUE)):
    F = np.full_like(y, y.mean()); Fv = np.full_like(yv, y.mean()); tr, va = [], []
    for m in range(400):
        t = DecisionTreeRegressor(max_depth=2).fit(x[:, None], y - F)
        F += lr * t.predict(x[:, None]); Fv += lr * t.predict(xv[:, None])
        tr.append(np.mean((y - F) ** 2)); va.append(np.mean((yv - Fv) ** 2))
    ax.plot(range(1, 401), va, color=c, label=f"learning rate {lr}: validation")
    ax.plot(range(1, 401), tr, color=c, ls=":", lw=1.4)
    print(lr, int(np.argmin(va)) + 1, round(min(va), 4), round(va[-1], 4))
ax.axhline(0.04, color=GREY, ls="--", lw=1); ax.text(330, 0.043, "noise", fontsize=9, color=GREY)
ax.set_ylim(0, 0.2); ax.set_xlabel("number of trees"); ax.set_ylabel("mean squared error"); ax.legend(fontsize=8.5)
ax.set_title("Dotted: training error, which only falls", fontsize=11)
save(fig, "l12-shrinkage")

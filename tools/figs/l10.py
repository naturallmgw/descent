import numpy as np, matplotlib.pyplot as plt
from style import *
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris

# impurity curves
p = np.linspace(0.001, 0.999, 400)
fig, ax = plt.subplots(figsize=(6.5, 3.3))
ent = -(p * np.log2(p) + (1 - p) * np.log2(1 - p)); gini = 1 - p ** 2 - (1 - p) ** 2; err = 1 - np.maximum(p, 1 - p)
ax.plot(p, ent, color=BLUE, label="entropy (bits)"); ax.plot(p, gini, color=ORANGE, label="Gini impurity"); ax.plot(p, err, color=GREY, ls="--", label="misclassification rate")
ax.set_xlabel("share of class 1 in a node, p"); ax.set_ylabel("impurity"); ax.legend(fontsize=8.5, loc="upper center", ncol=3); ax.set_ylim(0, 1.3)
ax.set_title("Pure nodes score 0, a 50/50 mix scores highest", fontsize=11)
save(fig, "l10-impurity")

# a depth-2 tree on two iris features: partition + diagram
iris = load_iris(); X = iris.data[:, 2:]; y = iris.target
t = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
tr = t.tree_
print([(i, tr.feature[i], round(tr.threshold[i], 2), tr.value[i].ravel().round(2), tr.n_node_samples[i]) for i in range(tr.node_count)])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
cols = [BLUE, ORANGE, TEAL]; names = iris.target_names
xx, yy = np.meshgrid(np.linspace(0.8, 7.2, 400), np.linspace(0, 2.7, 300))
Z = t.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
for c in range(3): a1.contourf(xx, yy, Z == c, levels=[0.5, 1.5], colors=[cols[c]], alpha=0.15)
for c, m in zip(range(3), "o^s"): a1.scatter(*X[y == c].T, s=14, color=cols[c], marker=m, label=str(names[c]))
th0 = tr.threshold[0]; th1 = tr.threshold[2]
assert tr.feature[0] == 1 and tr.feature[2] == 1
a1.axhline(th0, color=INK, lw=1.3); a1.axhline(th1, color=INK, lw=1.3)
a1.text(1.0, th0 + 0.06, "split 1", fontsize=9.5); a1.text(1.0, th1 + 0.06, "split 2", fontsize=9.5)
a1.set_xlabel("petal length (cm)"); a1.set_ylabel("petal width (cm)"); a1.legend(fontsize=9, loc="lower right"); a1.grid(False)
a1.set_xlim(0.8, 7.2); a1.set_ylim(0, 2.7)
a2.axis("off"); a2.set_xlim(0, 10); a2.set_ylim(0, 6.2)
def box(x, y, text, c=None):
    a2.text(x, y, text, ha="center", va="center", fontsize=9.3, bbox=dict(boxstyle="round,pad=0.45", fc=(c or "none"), ec=INK, alpha=0.9 if c else 1, lw=1))
def counts(i): v = tr.value[i].ravel() * tr.n_node_samples[i]; return " / ".join(str(int(round(a))) for a in v)
box(5, 5.5, f"petal width ≤ {th0:.2f}?\n{tr.n_node_samples[0]} flowers: {counts(0)}\nGini {tr.impurity[0]:.3f}")
box(2, 3.2, f"setosa\n{counts(1)}\nGini {tr.impurity[1]:.1f}", None)
box(7, 3.2, f"petal width ≤ {th1:.2f}?\n{tr.n_node_samples[2]} flowers: {counts(2)}\nGini {tr.impurity[2]:.3f}")
box(5.2, 0.8, f"versicolor\n{counts(3)}\nGini {tr.impurity[3]:.3f}"); box(8.8, 0.8, f"virginica\n{counts(4)}\nGini {tr.impurity[4]:.3f}")
for (x0, y0, x1, y1, lab) in ((4.2, 4.85, 2.6, 3.85, "yes"), (5.8, 4.85, 6.6, 3.95, "no"), (6.5, 2.5, 5.5, 1.45, "yes"), (7.5, 2.5, 8.5, 1.45, "no")):
    a2.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    a2.text((x0 + x1) / 2 + (0.25 if lab == "no" else -0.25), (y0 + y1) / 2, lab, fontsize=9, ha="center")
a2.text(5, 6.15, "counts are setosa / versicolor / virginica", ha="center", fontsize=9, style="italic")
save(fig, "l10-tree"); print(th0, th1, t.score(X, y))

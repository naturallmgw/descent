import numpy as np, matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_blobs
from style import *

z = np.linspace(-7, 7, 400); s = 1 / (1 + np.exp(-z))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.7))
ax = axs[0]; ax.plot(z, s, color=BLUE)
ax.axhline(0.5, color=GREY, ls="--", lw=1.2); ax.axvline(0, color=GREY, ls="--", lw=1.2)
ax.text(0.3, 0.08, "z = 0 gives 0.5:\nthe decision boundary", fontsize=10)
ax.set_xlabel("z = w·x + b  (the log-odds)"); ax.set_ylabel("σ(z) = P(y = 1)"); ax.set_title("The sigmoid squashes any score into a probability", fontsize=11)
ax = axs[1]; p = np.linspace(0.005, 0.995, 400)
ax.plot(p, -np.log(p), color=ORANGE, label="true label 1: loss −log p")
ax.plot(p, -np.log(1 - p), color=PURPLE, label="true label 0: loss −log(1 − p)")
ax.set_ylim(0, 5); ax.set_xlabel("predicted probability p of class 1"); ax.set_ylabel("loss")
ax.legend(fontsize=9.5, loc="upper center"); ax.set_title("Log-loss: confident and wrong is expensive", fontsize=11)
fig.tight_layout(); save(fig, "l4-sigmoid")

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
X, y = make_blobs(n_samples=160, centers=[[-1.2, -0.8], [1.2, 0.9]], cluster_std=1.0, random_state=1)
clf = LogisticRegression().fit(X, y)
xx, yy = np.meshgrid(np.linspace(-4.5, 4.5, 300), np.linspace(-4, 4.5, 300))
P = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
ax = axs[0]
cf = ax.contourf(xx, yy, P, levels=np.linspace(0, 1, 11), cmap="coolwarm", alpha=0.35)
cs = ax.contour(xx, yy, P, levels=[0.1, 0.5, 0.9], colors=[INK], linewidths=[1, 2.2, 1], linestyles=["--", "-", "--"])
ax.clabel(cs, fmt={0.1: "10%", 0.5: "50%", 0.9: "90%"}, fontsize=9)
ax.scatter(*X[y == 0].T, color=BLUE, s=14); ax.scatter(*X[y == 1].T, color=ORANGE, s=14, marker="s")
ax.set_title("Two classes: a straight boundary,\nprobability changing smoothly across it", fontsize=11); ax.set_xticks([]); ax.set_yticks([])
X3, y3 = make_blobs(n_samples=210, centers=[[-2, -1], [2, -1], [0, 2.2]], cluster_std=0.9, random_state=3)
clf3 = LogisticRegression().fit(X3, y3)
Z = clf3.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax = axs[1]
ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5, 2.5], colors=[BLUE, ORANGE, TEAL], alpha=0.15)
ax.contour(xx, yy, Z, levels=[0.5, 1.5], colors=[INK], linewidths=1.6)
for k, (c, m) in enumerate(zip((BLUE, ORANGE, TEAL), ("o", "s", "^"))):
    ax.scatter(*X3[y3 == k].T, color=c, s=14, marker=m)
ax.set_title("Three classes with softmax:\neach pair of classes is split by a straight line", fontsize=11); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); save(fig, "l4-boundary")

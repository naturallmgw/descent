from style import *
# Regenerates the training runs of lesson D6, cell 1, and plots them.
import numpy as np
from sklearn.datasets import load_digits
digits = load_digits()
images, labels = digits.images / 16, digits.target.copy()
perm = np.random.default_rng(0).permutation(len(labels))
tr, va, te = perm[:300], perm[300:800], perm[800:]          # 300 to train, 500 to validate, 997 to test
true_train = labels[tr].copy()
r = np.random.default_rng(1)
relabel = r.random(len(tr)) < 0.3
labels[tr[relabel]] = r.integers(0, 10, relabel.sum())       # careless labelling: some labels now wrong
wrong = labels[tr] != true_train
_=(f"{wrong.sum()} of 300 training labels are wrong ({wrong.mean():.0%}); validation and test labels are clean")

def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def init(seed, sizes=(64, 128, 128, 10)):
    r = np.random.default_rng(seed)
    return [a for n_in, n_out in zip(sizes[:-1], sizes[1:])
            for a in (r.normal(0, np.sqrt(2 / n_in), (n_in, n_out)), np.zeros(n_out))]
def predict(P, x):                                            # no dropout at prediction time
    h = x.reshape(len(x), -1)
    for i in range(0, len(P) - 2, 2): h = np.maximum(0, h @ P[i] + P[i + 1])
    return softmax(h @ P[-2] + P[-1])

def loss_and_grads(P, x, t, drop=0.0, smooth=0.0, rng=None):
    h = x.reshape(len(x), -1); inputs, cache = [h], []
    for i in range(0, len(P) - 2, 2):
        z = h @ P[i] + P[i + 1]; h = np.maximum(0, z)
        mask = (rng.random(h.shape) > drop) / (1 - drop) if drop > 0 else None   # dropout (cell 4)
        if mask is not None: h = h * mask
        cache.append((z, mask)); inputs.append(h)
    p = softmax(h @ P[-2] + P[-1]); n = len(t)
    target = np.full((n, 10), smooth / 10); target[np.arange(n), t] += 1 - smooth  # smoothing (cell 6)
    loss = -(target * np.log(p + 1e-12)).sum(1).mean()
    dz = (p - target) / n; G = [None] * len(P)
    for i in range(len(P) - 2, -1, -2):
        G[i], G[i + 1] = inputs[i // 2].T @ dz, dz.sum(0)
        if i > 0:
            z, mask = cache[i // 2 - 1]
            dh = dz @ P[i].T
            if mask is not None: dh = dh * mask
            dz = dh * (z > 0)
    return loss, G

def accuracy(P, idx, x=None):
    return (predict(P, images[idx] if x is None else x).argmax(1) == labels[idx]).mean()
def val_loss(P):
    p = predict(P, images[va]); return -np.log(p[np.arange(len(va)), labels[va]] + 1e-12).mean()

def train(epochs=100, lr=1e-3, wd=0.0, drop=0.0, augment=None, smooth=0.0, patience=None, seed=0):
    P = init(seed); r = np.random.default_rng(seed)
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; step = 0
    hist, best = [], (np.inf, None, 0)
    for epoch in range(1, epochs + 1):
        order = r.permutation(tr)
        for s in range(0, len(order), 32):
            b = order[s:s + 32]; xb = images[b] if augment is None else augment(images[b], r)
            _, G = loss_and_grads(P, xb, labels[b], drop, smooth, r); step += 1
            for i, (p, g, mi, vi) in enumerate(zip(P, G, m, v)):         # AdamW
                if wd and i % 2 == 0: p -= lr * wd * p                     # decoupled weight decay (cell 3)
                mi *= 0.9; mi += 0.1 * g; vi *= 0.999; vi += 0.001 * g * g
                p -= lr * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
        hist.append((accuracy(P, tr), accuracy(P, va), val_loss(P)))
        if patience:                                                       # early stopping (cell 2)
            if hist[-1][2] < best[0]: best = (hist[-1][2], [p.copy() for p in P], epoch)
            elif epoch - best[2] >= patience: return np.array(hist), best[1], best[2]
    return np.array(hist), P, epochs


h0, _, _ = train()
h1, _, _ = train(drop=0.5)
ep = np.arange(1, 101)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
a1.plot(ep, h0[:, 0], color=GREY, lw=2, label="no regularisation: train (given labels)")
a1.plot(ep, h0[:, 1], color=ORANGE, lw=2, label="no regularisation: validation")
a1.plot(ep, h1[:, 0], color=GREY, lw=2, ls="--", label="dropout 0.5: train (given labels)")
a1.plot(ep, h1[:, 1], color=BLUE, lw=2, label="dropout 0.5: validation")
a1.axhline(215 / 300, color=INK, lw=0.8, ls=":"); a1.text(100, 215 / 300 - 0.05, "a model that learned only the real pattern", ha="right", fontsize=8.5)
a1.set_xlabel("epoch"); a1.set_ylabel("accuracy"); a1.set_ylim(0.2, 1.02); a1.legend(frameon=False, fontsize=8, loc="lower right")
a2.plot(ep, h0[:, 2], color=ORANGE, lw=2, label="no regularisation")
a2.plot(ep, h1[:, 2], color=BLUE, lw=2, label="dropout 0.5")
best = h0[:, 2].argmin()
a2.plot(best + 1, h0[best, 2], "o", color=INK); a2.annotate("early stopping\nwould keep this", (best + 1, h0[best, 2]), (best + 12, 1.25), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK))
a2.set_xlabel("epoch"); a2.set_ylabel("validation loss"); a2.set_ylim(0.4, 2.2); a2.legend(frameon=False, fontsize=9)
fig.tight_layout(); save(fig, "d6-curves")

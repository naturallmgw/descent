from style import *
from matplotlib.patches import FancyBboxPatch
# Lesson D8 figure: a residual block, and the training runs of cell 2.
import numpy as np, copy
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.datasets import load_digits
digits = load_digits(); images, labels = digits.images / 16, digits.target

# --- the same layers as in D7, written more compactly ---
def im2col(x, k, pad):
    N, C, H, W = x.shape
    win = sliding_window_view(np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))), (k, k), axis=(2, 3))
    Ho, Wo = win.shape[2:4]
    return win.transpose(0, 2, 3, 1, 4, 5).reshape(N * Ho * Wo, C * k * k), (N, C, H, W, Ho, Wo)
def col2im(cols, shape, k, pad):
    N, C, H, W, Ho, Wo = shape
    cols = cols.reshape(N, Ho, Wo, C, k, k).transpose(0, 3, 4, 5, 1, 2)
    xp = np.zeros((N, C, H + 2 * pad, W + 2 * pad))
    for i in range(k):
        for j in range(k): xp[:, :, i:i + Ho, j:j + Wo] += cols[:, :, i, j]
    return xp[:, :, pad:pad + H, pad:pad + W]
class Conv:
    def __init__(s, ci, co, k, pad, r): s.k, s.pad = k, pad; s.params = [r.normal(0, np.sqrt(2 / (ci * k * k)), (co, ci, k, k)), np.zeros(co)]
    def forward(s, x):
        W = s.params[0]; s.cols, s.shape = im2col(x, s.k, s.pad); N, *_, Ho, Wo = s.shape
        return (s.cols @ W.reshape(len(W), -1).T + s.params[1]).reshape(N, Ho, Wo, -1).transpose(0, 3, 1, 2)
    def backward(s, g):
        W = s.params[0]; g = g.transpose(0, 2, 3, 1).reshape(-1, len(W))
        s.grads = [(g.T @ s.cols).reshape(W.shape), g.sum(0)]; return col2im(g @ W.reshape(len(W), -1), s.shape, s.k, s.pad)
class MaxPool:
    params = []
    def forward(s, x):
        N, C, H, W = x.shape; xr = x.reshape(N, C, H // 2, 2, W // 2, 2); o = xr.max(axis=(3, 5))
        s.mask, s.shape = xr == o[:, :, :, None, :, None], x.shape; return o
    def backward(s, g): s.grads = []; return (s.mask * g[:, :, :, None, :, None]).reshape(s.shape)
class GlobalAvgPool:
    params = []
    def forward(s, x): s.shape = x.shape; return x.mean(axis=(2, 3))
    def backward(s, g): s.grads = []; N, C, H, W = s.shape; return np.broadcast_to(g[:, :, None, None] / (H * W), s.shape).copy()
class ReLU:
    params = []
    def forward(s, x): s.x = x; return np.maximum(0, x)
    def backward(s, g): s.grads = []; return g * (s.x > 0)
class Flatten:
    params = []
    def forward(s, x): s.shape = x.shape; return x.reshape(len(x), -1)
    def backward(s, g): s.grads = []; return g.reshape(s.shape)
class Linear:
    def __init__(s, ni, no, r, scale=None):
        s.params = [r.normal(0, np.sqrt(2 / ni) if scale is None else scale, (ni, no)), np.zeros(no)]
    def forward(s, x): s.x = x; return x @ s.params[0] + s.params[1]
    def backward(s, g): s.grads = [s.x.T @ g, g.sum(0)]; return g @ s.params[0].T
class Net:
    def __init__(s, *layers): s.layers = list(layers)
    def forward(s, x):
        for l in s.layers: x = l.forward(x)
        return x
    def backward(s, g):
        for l in reversed(s.layers): g = l.backward(g)
        return g
    @property
    def params(s): return [p for l in s.layers for p in l.params]
    @property
    def grads(s): return [g for l in s.layers for g in l.grads]

# --- new: a residual block computes x + F(x), where F is any small network ---
class Residual:
    def __init__(s, *layers): s.f = Net(*layers); s.params = s.f.params
    def forward(s, x): return x + s.f.forward(x)
    def backward(s, g):
        dx = s.f.backward(g); s.grads = s.f.grads
        return g + dx                                   # the gradient reaches x along two paths: straight, and through F

def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def loss_and_backward(net, x, t):
    p = softmax(net.forward(x)); n = len(t); g = p.copy(); g[np.arange(n), t] -= 1
    net.backward(g / n); return -np.log(p[np.arange(n), t] + 1e-12).mean()
def accuracy(net, x, t): return (net.forward(x).argmax(1) == t).mean()

def train(net, x, t, epochs, lr=3e-3, opt="adam", params=None, seed=0, batch=32):
    """Adam or SGD with momentum; only the arrays in `params` are updated (default: all)."""
    r = np.random.default_rng(seed); P = net.params if params is None else params
    ids = {id(p) for p in P}; m = [np.zeros_like(p) for p in net.params]; v = [np.zeros_like(p) for p in net.params]
    history, step = [], 0
    for epoch in range(epochs):
        order, total = r.permutation(len(t)), 0
        for s in range(0, len(t), batch):
            b = order[s:s + batch]; total += loss_and_backward(net, x[b], t[b]) * len(b); step += 1
            for p, g, mi, vi in zip(net.params, net.grads, m, v):
                if id(p) not in ids: continue
                if opt == "adam":
                    mi *= 0.9; mi += 0.1 * g; vi *= 0.999; vi += 0.001 * g * g
                    p -= lr * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
                else:
                    mi *= 0.9; mi += g; p -= lr * mi
        history.append(total / len(t))
    return history


X = images.reshape(len(images), 1, 8, 8)
perm = np.random.default_rng(0).permutation(len(labels)); tr, va = perm[:1400], perm[1400:]

def plain(depth, seed=0):                            # depth dense layers of width 64
    r = np.random.default_rng(seed); layers = [Flatten(), Linear(64, 64, r), ReLU()]
    for _ in range(depth - 1): layers += [Linear(64, 64, r), ReLU()]
    return Net(*layers, Linear(64, 10, r))
def residual(depth, seed=0):                         # the same depth, as residual blocks of two layers each
    r = np.random.default_rng(seed); layers = [Flatten(), Linear(64, 64, r), ReLU()]
    for _ in range((depth - 1) // 2):
        layers.append(Residual(Linear(64, 64, r), ReLU(), Linear(64, 64, r, scale=0)))  # F starts at zero
    return Net(*layers, Linear(64, 10, r))

curves = {}
for name, net in [("plain, 3 layers", plain(3)), ("plain, 21 layers", plain(21)), ("plain, 41 layers", plain(41)),
                  ("residual, 21 layers", residual(21)), ("residual, 41 layers", residual(41))]:
    curves[name] = train(net, X[tr], labels[tr], epochs=15, lr=0.01, opt="sgd")
    _=(f"{name:20s} final training loss {curves[name][-1]:.3f}, validation accuracy {accuracy(net, X[va], labels[va]):.1%}")


fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw=dict(width_ratios=[1, 1.6]))
a1.axis("off"); a1.set_xlim(0, 10); a1.set_ylim(0, 10)
def box(y, text, col):
    a1.add_patch(FancyBboxPatch((2.2, y - 0.45), 3.6, 0.9, boxstyle="round,pad=0.08", facecolor=col, alpha=0.25, edgecolor=col, lw=1.5))
    a1.text(4, y, text, ha="center", va="center", fontsize=10)
a1.text(4, 9.5, "x", ha="center", va="center", fontsize=13, style="italic")
box(7.6, "linear", BLUE); box(6.2, "ReLU", PURPLE); box(4.8, "linear", BLUE)
for y0, y1 in [(9.2, 8.1), (7.1, 6.7), (5.7, 5.3), (4.3, 3.1)]:
    a1.annotate("", xy=(4, y1), xytext=(4, y0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
a1.add_patch(plt.Circle((4, 2.7), 0.4, facecolor="none", edgecolor=ORANGE, lw=2)); a1.text(4, 2.7, "+", ha="center", va="center", fontsize=14, color=ORANGE)
a1.annotate("", xy=(4.4, 2.75), xytext=(4.3, 9.3), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2, connectionstyle="arc3,rad=-0.55"))
a1.text(8.0, 6.2, "shortcut:\nx is added\nback unchanged", ha="center", va="center", fontsize=9.5, color=ORANGE)
a1.text(1.0, 6.2, "F(x)", ha="center", va="center", fontsize=11, style="italic")
a1.annotate("", xy=(4, 1.3), xytext=(4, 2.3), arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
a1.text(4, 0.8, "x + F(x)", ha="center", va="center", fontsize=12, style="italic")
a1.set_title("A residual block", fontsize=11)
cols = {"plain, 3 layers": GREY, "plain, 21 layers": PINK, "plain, 41 layers": ORANGE, "residual, 21 layers": TEAL, "residual, 41 layers": BLUE}
for name, c in curves.items():
    a2.plot(range(1, 16), c, "--" if name.startswith("plain") else "-", color=cols[name], label=name)
a2.set_yscale("log"); a2.set_xlabel("epoch"); a2.set_ylabel("training loss"); a2.legend(fontsize=9)
a2.set_title("Training loss on the digits, SGD with momentum", fontsize=11)
fig.tight_layout(); save(fig, "d8-residual")

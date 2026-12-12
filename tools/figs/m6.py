import numpy as np, matplotlib.pyplot as plt
from style import *

f = lambda x: (x - 3) ** 2; df = lambda x: 2 * (x - 3)
fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
xs = np.linspace(-2, 8, 300)
for ax, lr, title in zip(axs, (0.05, 0.5, 0.9, 1.05), ("too small: crawls", "just right: one step", "large: zig-zags in", "too large: blows up")):
    ax.plot(xs, f(xs), color=INK, lw=1.8)
    x = 0.0; pts = [x]
    for i in range(8): x -= lr * df(x); pts.append(x)
    pts = np.array(pts)
    ax.plot(pts, f(pts), "-o", color=ORANGE, ms=4, lw=1.2)
    ax.set_title(f"learning rate {lr}\n{title}", fontsize=10.5)
    ax.set_xlim(-2, 8); ax.set_ylim(-1, 26)
save(fig, "m6-lr")

def rb(x, y): return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2
def rbg(p): x, y = p; return np.array([-2 * (1 - x) - 400 * x * (y - x ** 2), 200 * (y - x ** 2)])
def run(kind, lr, n=2000):
    p = np.array([-1.5, 2.0]); m = np.zeros(2); v = np.zeros(2); P = [p.copy()]
    for t in range(1, n + 1):
        g = rbg(p)
        if kind == "gd": p = p - lr * g
        elif kind == "mom": m = 0.9 * m + g; p = p - lr * m
        elif kind == "rms": v = 0.9 * v + 0.1 * g ** 2; p = p - lr * g / (np.sqrt(v) + 1e-8)
        else:
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g ** 2
            p = p - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        P.append(p.copy())
    return np.array(P)
X, Y = np.meshgrid(np.linspace(-2, 2, 300), np.linspace(-1, 3, 300))
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.1]})
ax.contour(X, Y, np.log10(rb(X, Y) + 1e-3), levels=18, colors=GREY, linewidths=0.7, alpha=0.8)
for kind, lr, c, lab, ls in (("gd", 1e-3, BLUE, "gradient descent", "-"), ("mom", 1e-3, ORANGE, "momentum", "-"), ("rms", 3e-3, PURPLE, "RMSProp", "--"), ("adam", 5e-2, TEAL, "Adam", "-")):
    P = run(kind, lr)
    ax.plot(P[:, 0], P[:, 1], color=c, lw=1.5, label=lab, alpha=0.85, ls=ls)
    ax.plot([P[-1, 0]], [P[-1, 1]], "s", color=c, ms=7, zorder=7)
    ax2.semilogy(rb(P[:, 0], P[:, 1]) + 1e-16, color=c, lw=1.8, label=lab, ls=ls)
ax.plot([-1.5], [2.0], "o", color=INK, ms=7); ax.text(-1.45, 2.12, "start", fontsize=10.5)
ax.plot([1], [1], "*", color=PINK, ms=16, zorder=6); ax.text(1.08, 1.12, "minimum (1, 1)", fontsize=10.5)
ax.set_xlim(-2, 2); ax.set_ylim(-1, 3); ax.legend(loc="lower right", frameon=False, fontsize=10)
ax.set_title("Paths (squares mark where each one is after 2,000 steps)", fontsize=11)
ax2.set_xlabel("step"); ax2.set_ylabel("loss (log scale)"); ax2.set_ylim(1e-13, 1e3)
ax2.set_title("Loss as the race goes on", fontsize=11); ax2.legend(frameon=False, fontsize=10)
save(fig, "m6-race")

g = lambda x: 0.05 * x ** 4 - 0.5 * x ** 2 + 0.3 * x + 2
fig, ax = plt.subplots(figsize=(7.5, 3.6))
xs = np.linspace(-3.6, 3.4, 300); ax.plot(xs, g(xs), color=INK, lw=2.2)
from scipy.optimize import minimize_scalar
a = minimize_scalar(g, bounds=(-4, 0), method="bounded").x; b = minimize_scalar(g, bounds=(0, 4), method="bounded").x
c = minimize_scalar(lambda x: -g(x), bounds=(-1, 1), method="bounded").x
ax.plot([a], [g(a)], "o", color=TEAL, ms=9); ax.text(a, g(a) - 0.55, "global minimum", ha="center", color=TEAL, fontsize=10.5)
ax.plot([b], [g(b)], "o", color=ORANGE, ms=9); ax.text(b, g(b) - 0.55, "local minimum", ha="center", color=ORANGE, fontsize=10.5)
ax.plot([c], [g(c)], "o", color=PURPLE, ms=9); ax.text(c, g(c) + 0.3, "local maximum: gradient is zero here too", ha="center", color=PURPLE, fontsize=10.5)
ax.set_ylim(-0.6, 4.2); ax.set_xlabel("parameter"); ax.set_ylabel("loss")
save(fig, "m6-landscape")

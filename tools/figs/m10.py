import numpy as np, matplotlib.pyplot as plt
from scipy import stats, optimize
from style import *

def H(p):
    p = np.asarray(p, float); p = p[p > 0]; return -(p * np.log2(p)).sum()

# entropy
fig, axs = plt.subplots(1, 4, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
p = np.linspace(0.001, 0.999, 400)
hb = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
ax = axs[0]; ax.plot(p, hb, color=BLUE)
ax.set_xlabel("P(heads)"); ax.set_ylabel("entropy (bits)"); ax.set_title("A coin's entropy")
ax.annotate("fair: 1 bit", (0.5, 1), (0.55, 0.55), arrowprops=dict(arrowstyle="->", color=INK), fontsize=10)
for ax, dist, c, name in zip(axs[1:], ([0.25] * 4, [0.5, 0.25, 0.125, 0.125], [0.97, 0.01, 0.01, 0.01]), (TEAL, PURPLE, ORANGE), ("uniform", "uneven", "nearly certain")):
    ax.bar(["A", "B", "C", "D"], dist, color=c); ax.set_ylim(0, 1.05)
    ax.set_title(f"{name}\nH = {H(dist):.2f} bits", fontsize=10.5)
fig.tight_layout(); save(fig, "m10-entropy")

# loss
fig, ax = plt.subplots(figsize=(8, 3.6))
q = np.linspace(0.005, 1, 400)
ax.plot(q, -np.log(q), color=BLUE, label="cross-entropy, −log p")
ax.plot(q, (1 - q) ** 2, color=ORANGE, label="squared error, (1 − p)²")
ax.set_ylim(0, 5); ax.set_xlabel("probability the model gave to the correct class"); ax.set_ylabel("loss")
ax.legend(); ax.set_title("Cross-entropy punishes confident mistakes without limit")
save(fig, "m10-loss")

# KL asymmetry
x = np.linspace(-8, 8, 4001); dx = x[1] - x[0]
pdens = 0.5 * stats.norm.pdf(x, -2.5, 0.8) + 0.5 * stats.norm.pdf(x, 2.5, 0.8)
def kl(a, b): a = np.maximum(a, 1e-300); b = np.maximum(b, 1e-300); return np.sum(a * np.log(a / b)) * dx
fwd = optimize.minimize(lambda v: kl(pdens, stats.norm.pdf(x, v[0], np.exp(v[1]))), [0.3, 0.5]).x
rev = optimize.minimize(lambda v: kl(stats.norm.pdf(x, v[0], np.exp(v[1])), pdens), [1.0, 0.0]).x
print("forward", fwd[0], np.exp(fwd[1]), " reverse", rev[0], np.exp(rev[1]))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for ax, (m, ls), title in zip(axs, (fwd, rev), ("minimise KL(p‖q): q covers everything", "minimise KL(q‖p): q picks one peak")):
    ax.fill_between(x, pdens, color=GREY, alpha=0.5, label="p, the data")
    ax.plot(x, stats.norm.pdf(x, m, np.exp(ls)), color=PURPLE, label="q, a single Gaussian")
    ax.set_title(title, fontsize=11); ax.set_xlim(-6, 6)
axs[0].legend(fontsize=9, loc="upper left")
fig.tight_layout(); save(fig, "m10-kl")

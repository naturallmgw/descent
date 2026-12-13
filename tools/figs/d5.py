from style import *
import numpy as np
# left: spread of pre-activations layer by layer; right: gradient size layer by layer (20 layers)
rng = np.random.default_rng(0); x = rng.normal(0, 1, (1000, 256))
acts = {"tanh": (np.tanh, lambda z, h: 1 - h**2), "relu": (lambda z: np.maximum(0, z), lambda z, h: (z > 0) * 1.0),
        "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z, h: h * (1 - h))}
def run(act, scale, L=20, n=256):
    r = np.random.default_rng(1); h = x; zs, Ws, cache = [], [], []
    for l in range(L):
        W = r.normal(0, scale, (n, n)); z = h @ W; hn = acts[act][0](z)
        cache.append((h, z, hn)); Ws.append(W); zs.append(z.std()); h = hn
    g = np.ones_like(h) / len(h); gn = []
    for (h, z, hn), W in zip(reversed(cache), reversed(Ws)):
        g = g * acts[act][1](z, hn); gn.append(np.linalg.norm(h.T @ g)); g = g @ W.T
    return np.array(zs), np.array(gn[::-1])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
layers = np.arange(1, 21)
for lab, act, sc, col in [("tanh, std 0.01", "tanh", 0.01, GREY), ("tanh, Xavier", "tanh", np.sqrt(1 / 256), BLUE),
                          ("ReLU, Xavier", "relu", np.sqrt(1 / 256), PURPLE), ("ReLU, He", "relu", np.sqrt(2 / 256), ORANGE),
                          ("ReLU, std 0.1", "relu", 0.1, PINK), ("sigmoid, Xavier", "sigmoid", np.sqrt(1 / 256), TEAL)]:
    zs, gn = run(act, sc)
    if act != "sigmoid": a1.semilogy(layers, np.maximum(zs, 1e-12), "-o", ms=3, color=col, label=lab)
    if lab in ("tanh, Xavier", "ReLU, He", "sigmoid, Xavier"):
        a2.semilogy(layers, gn, "-o", ms=3, color=col, label=lab)
a1.set_xlabel("layer"); a1.set_ylabel("spread (std) of the layer's inputs z"); a1.set_title("Forward: the signal", fontsize=11)
a1.set_ylim(1e-6, 1e2); a1.legend(frameon=False, fontsize=8.5, loc="lower left")
a2.set_xlabel("layer"); a2.set_ylabel("size of the weight gradient"); a2.set_title("Backward: the gradient", fontsize=11)
a2.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout(); save(fig, "d5-signal")

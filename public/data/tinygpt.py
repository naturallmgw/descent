"""The GPT of lesson D12 (Attention and transformers): forward and backward passes in NumPy.
Parameters live in a dict p; forward(p, idx, targets, mask) returns logits and a cache, backward(p, cache) the gradients.
hidden(p, idx) and backward_hidden(p, dhf, cf, caches, idx) stop at the final hidden states, for putting a new head on top (lesson X3)."""
import numpy as np

def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True); e = np.exp(z); return e / e.sum(axis, keepdims=True)

def ln_fwd(x, g, b, eps=1e-5):                  # layer norm (D5), with what the backward pass needs
    mu = x.mean(-1, keepdims=True); inv = 1 / np.sqrt(x.var(-1, keepdims=True) + eps); xh = (x - mu) * inv
    return g * xh + b, (xh, inv, g)
def ln_bwd(dy, c):
    xh, inv, g = c; N = xh.shape[-1]; dxh = dy * g
    dx = inv / N * (N * dxh - dxh.sum(-1, keepdims=True) - xh * (dxh * xh).sum(-1, keepdims=True))
    return dx, (dy * xh).reshape(-1, N).sum(0), dy.reshape(-1, N).sum(0)

def init(V, T, d=32, H=2, L=2, seed=0):
    r = np.random.default_rng(seed); s = 0.02
    p = {"tok": r.normal(0, s, (V, d)), "pos": r.normal(0, s, (T, d)),           # token and position embeddings
         "gf": np.ones(d), "bf": np.zeros(d), "Wout": r.normal(0, s, (d, V)), "H": H, "L": L}
    for l in range(L):                                                           # L transformer blocks
        p.update({f"g1{l}": np.ones(d), f"b1{l}": np.zeros(d), f"Wqkv{l}": r.normal(0, s, (d, 3 * d)),
                  f"Wo{l}": r.normal(0, s / np.sqrt(2 * L), (d, d)), f"g2{l}": np.ones(d), f"b2{l}": np.zeros(d),
                  f"W1{l}": r.normal(0, s, (d, 4 * d)), f"c1{l}": np.zeros(4 * d),
                  f"W2{l}": r.normal(0, s / np.sqrt(2 * L), (4 * d, d)), f"c2{l}": np.zeros(d)})
    return p

def hidden(p, idx):                             # the transformer without its output layer: final hidden states
    B, T = idx.shape; H, L = p["H"], p["L"]; d = p["tok"].shape[1]; dh = d // H
    x = p["tok"][idx] + p["pos"][:T]; caches = []; future = np.triu(np.ones((T, T), bool), 1)
    for l in range(L):
        h, c1 = ln_fwd(x, p[f"g1{l}"], p[f"b1{l}"])                               # 1. attention sub-layer
        q, k, v = [t.reshape(B, T, H, dh).transpose(0, 2, 1, 3) for t in np.split(h @ p[f"Wqkv{l}"], 3, -1)]
        S = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh); S[..., future] = -1e9
        P = softmax(S); O = (P @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
        x = x + O @ p[f"Wo{l}"]                                                  # residual connection
        h2, c2 = ln_fwd(x, p[f"g2{l}"], p[f"b2{l}"])                             # 2. MLP sub-layer
        a = h2 @ p[f"W1{l}"] + p[f"c1{l}"]; z = np.maximum(a, 0)
        x = x + z @ p[f"W2{l}"] + p[f"c2{l}"]                                    # residual connection
        caches.append((h, c1, q, k, v, P, O, h2, c2, a, z))
    hf, cf = ln_fwd(x, p["gf"], p["bf"])
    return hf, cf, caches

def forward(p, idx, targets=None, mask=None):
    B, T = idx.shape; hf, cf, caches = hidden(p, idx); logits = hf @ p["Wout"]
    if targets is None: return logits, caches
    m = np.ones((B, T)) if mask is None else mask                               # which positions count in the loss
    lp = logits - logits.max(-1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    loss = -(np.take_along_axis(lp, targets[..., None], -1)[..., 0] * m).sum() / m.sum()
    return logits, (loss, idx, targets, m, lp, hf, cf, caches)

def backward(p, cache):
    loss, idx, targets, m, lp, hf, cf, caches = cache
    B, T = idx.shape; H, L = p["H"], p["L"]; d = p["tok"].shape[1]; dh = d // H; g = {}
    dlog = np.exp(lp); np.put_along_axis(dlog, targets[..., None], np.take_along_axis(dlog, targets[..., None], -1) - 1, -1)
    dlog *= (m / m.sum())[..., None]                                             # softmax minus one-hot, as in D4
    g["Wout"] = hf.reshape(-1, d).T @ dlog.reshape(-1, dlog.shape[-1])
    return backward_hidden(p, dlog @ p["Wout"].T, cf, caches, idx, g)

def backward_hidden(p, dhf, cf, caches, idx, g=None):   # gradients of everything below the hidden states, given dLoss/dhf
    B, T = idx.shape; H, L = p["H"], p["L"]; d = p["tok"].shape[1]; dh = d // H; g = {} if g is None else g
    dx, g["gf"], g["bf"] = ln_bwd(dhf, cf)
    for l in reversed(range(L)):
        h, c1, q, k, v, P, O, h2, c2, a, z = caches[l]
        g[f"c2{l}"] = dx.reshape(-1, d).sum(0); g[f"W2{l}"] = z.reshape(-1, 4 * d).T @ dx.reshape(-1, d)
        da = (dx @ p[f"W2{l}"].T) * (a > 0)
        g[f"c1{l}"] = da.reshape(-1, 4 * d).sum(0); g[f"W1{l}"] = h2.reshape(-1, d).T @ da.reshape(-1, 4 * d)
        dh2, g[f"g2{l}"], g[f"b2{l}"] = ln_bwd(da @ p[f"W1{l}"].T, c2); dx = dx + dh2      # through the residual
        g[f"Wo{l}"] = O.reshape(-1, d).T @ dx.reshape(-1, d)
        dO = (dx @ p[f"Wo{l}"].T).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        dP = dO @ v.transpose(0, 1, 3, 2); dv = P.transpose(0, 1, 3, 2) @ dO
        dS = P * (dP - (dP * P).sum(-1, keepdims=True)) / np.sqrt(dh)                     # softmax backward
        dq = dS @ k; dk = dS.transpose(0, 1, 3, 2) @ q
        dqkv = np.concatenate([t.transpose(0, 2, 1, 3).reshape(B, T, d) for t in (dq, dk, dv)], -1)
        g[f"Wqkv{l}"] = h.reshape(-1, d).T @ dqkv.reshape(-1, 3 * d)
        dh1, g[f"g1{l}"], g[f"b1{l}"] = ln_bwd(dqkv @ p[f"Wqkv{l}"].T, c1); dx = dx + dh1
    g["pos"] = np.zeros_like(p["pos"]); g["pos"][:T] = dx.sum(0)
    g["tok"] = np.zeros_like(p["tok"]); np.add.at(g["tok"], idx, dx)
    return g

"""Train the sentiment transformer that lesson X3 downloads: the small GPT of lesson D12 (public/data/tinygpt.py),
with a two-class head on the average of its final hidden states, trained from scratch on the MADE-UP Trailhead
reviews (public/data/trailhead-reviews.b64, made by tools/data/reviews.py). 1-2 stars are negative, 4-5
positive, 3 left out. Saves 16-bit weights and the tokenizer's word list to public/data/trailhead-transformer.b64.
Run from the site folder:  python tools/data/train_review_transformer.py   (about six minutes on one CPU core)
"""
import re, io, gzip, base64, time, numpy as np, pandas as pd
exec(open("public/data/tinygpt.py").read())

pub = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(open("public/data/trailhead-reviews.b64").read()))))
pub = pub[pub.stars != 3].drop_duplicates("text").reset_index(drop=True)
y = (pub.stars >= 4).astype(int).values
vocab = ["<pad>", "<unk>", "<bos>", "<eos>"] + open("tools/data/review-words.txt").read().split()
stoi = {w: i for i, w in enumerate(vocab)}; T = 48
tok = lambda s: re.findall(r"[a-z]+|[.,!]", s.lower())
enc = lambda s: [2] + [stoi.get(w, 1) for w in tok(s)][:T - 2] + [3]
E = [enc(s) for s in pub.text]; ln = np.array([len(e) for e in E])
ID = np.array([e + [0] * (T - len(e)) for e in E])
r = np.random.default_rng(0); val = r.choice(len(pub), 2000, replace=False); tr = np.setdiff1d(np.arange(len(pub)), val)
print(f"{len(pub)} reviews ({len(tr)} to train on), {len(vocab)} tokens in the vocabulary")

def features(p, ix):                         # average of the final hidden states over the review's words
    t = ln[ix].max(); hf, cf, caches = hidden(p, ID[ix, :t])
    w = ((np.arange(t) >= 1) & (np.arange(t) < ln[ix][:, None] - 1)).astype(float); w /= w.sum(1, keepdims=True)
    return (w[..., None] * hf).sum(1), w, cf, caches, t

p = init(len(vocab), T, d=48, H=4, L=2, seed=1); del p["Wout"]           # no next-word layer: a sentiment head instead
p["Wc"], p["bc"] = np.zeros((48, 2)), np.zeros(2)
keys = [k for k in p if isinstance(p[k], np.ndarray)]
m = {k: np.zeros_like(p[k]) for k in keys}; v = {k: np.zeros_like(p[k]) for k in keys}
epochs, bs, s, t0 = 12, 64, 0, time.time(); steps = epochs * int(np.ceil(len(tr) / bs))
for ep in range(epochs):
    for i, b in enumerate(np.array_split(r.permutation(tr), int(np.ceil(len(tr) / bs)))):
        h, w, cf, caches, t = features(p, b); B = len(b)
        pr = softmax(h @ p["Wc"] + p["bc"]); dl = pr.copy(); dl[np.arange(B), y[b]] -= 1; dl /= B
        g = backward_hidden(p, w[..., None] * (dl @ p["Wc"].T)[:, None, :], cf, caches, ID[b, :t],
                            {"Wc": h.T @ dl, "bc": dl.sum(0)})
        s += 1; lr = 2e-3 * min(1, s / 200) * 0.5 * (1 + np.cos(np.pi * s / steps))
        for k in keys:
            m[k] = 0.9 * m[k] + 0.1 * g[k]; v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** s)) / (np.sqrt(v[k] / (1 - 0.999 ** s)) + 1e-8)
    acc = np.mean(np.concatenate([(features(p, c)[0] @ p["Wc"] + p["bc"]).argmax(1) == y[c] for c in np.array_split(val, 8)]))
    print(f"epoch {ep + 1}: validation accuracy {acc:.3f} ({time.time() - t0:.0f} s)")

q = {k: p[k].astype(np.float16).astype(np.float64) for k in keys}; q["H"], q["L"] = p["H"], p["L"]
acc16 = np.mean(np.concatenate([(features(q, c)[0] @ q["Wc"] + q["bc"]).argmax(1) == y[c] for c in np.array_split(val, 8)]))
buf = io.BytesIO()
np.savez_compressed(buf, **{k: p[k].astype(np.float16) for k in keys}, H=p["H"], L=p["L"], vocab=np.array(vocab))
open("public/data/trailhead-transformer.b64", "w").write(base64.b64encode(buf.getvalue()).decode())
print(f"16-bit validation accuracy {acc16:.3f}; saved {len(base64.b64encode(buf.getvalue())) // 1024} KB")

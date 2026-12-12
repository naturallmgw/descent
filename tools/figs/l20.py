import numpy as np, matplotlib.pyplot as plt
from style import *
# the same simulated ratings as the lesson
r = np.random.default_rng(0)
nu, ni, k = 800, 500, 4
genres = ["action", "comedy", "drama", "horror", "romance", "sci-fi"]
G = (r.random((ni, 6)) < 0.1).astype(float); G[np.arange(ni), r.integers(0, 6, ni)] = 1  # every movie has >=1 genre
# true item factors partly from genres, partly hidden
W = r.normal(0, 0.6, (6, k)); V = G @ W + r.normal(0, 0.4, (ni, k))
U = r.normal(0, 0.6, (nu, k))
bu = r.normal(0, 0.35, nu); bi = r.normal(0, 0.45, ni)
pop = np.exp(r.normal(0, 1.0, ni)); pop /= pop.sum()
activity = r.lognormal(3.0, 0.7, nu).astype(int) + 5
rows, cols = [], []
for u in range(nu):
    m = min(activity[u], ni // 2)
    # people pick popular movies and ones they'd like
    taste = U[u] @ V.T + bi
    w = pop * np.exp(0.8 * taste); w /= w.sum()
    its = r.choice(ni, m, replace=False, p=w); rows += [u]*m; cols += list(its)
rows, cols = np.array(rows), np.array(cols)
true = 3.6 + bu[rows] + bi[cols] + np.sum(U[rows] * V[cols], 1)
ratings = np.clip(np.round(true + r.normal(0, 0.5, len(rows))), 1, 5)
#print("ratings", len(ratings), "density", len(ratings)/(nu*ni), "mean", ratings.mean(), np.bincount(ratings.astype(int))[1:])
# small window of the matrix: 25 most active users x 40 most rated movies
act = np.bincount(rows, minlength=nu); top_u = np.argsort(-act)[:25]
cnt = np.bincount(cols, minlength=ni); top_i = np.argsort(-cnt)[:40]
Rm = np.full((nu, ni), np.nan); Rm[rows, cols] = ratings
win = Rm[np.ix_(top_u, top_i)]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
cm = plt.get_cmap("viridis").copy(); cm.set_bad(color=(0, 0, 0, 0))
axs[0].imshow(np.ma.masked_invalid(win), cmap=cm, vmin=1, vmax=5, aspect="auto")
axs[0].set_title(f"Known ratings: {np.isfinite(win).mean():.0%} of the busiest corner", fontsize=11); axs[0].set_xlabel("movies"); axs[0].set_ylabel("users")
# full completion from the true model, for the picture
full = np.clip(3.6 + bu[:, None] + bi[None, :] + U @ V.T, 1, 5)[np.ix_(top_u, top_i)]
im = axs[1].imshow(full, cmap="viridis", vmin=1, vmax=5, aspect="auto")
axs[1].set_title("The goal: a predicted rating in every gap", fontsize=11); axs[1].set_xlabel("movies")
for ax in axs: ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
cb = fig.colorbar(im, ax=axs, fraction=0.025); cb.set_label("rating")
save(fig, "l20-matrix")
print("window density", np.isfinite(win).mean(), "overall", len(ratings) / (nu * ni))

# movie map: item factors from ALS, projected to 2D
r2 = np.random.default_rng(0); test = np.zeros(len(rows), bool)
mu = ratings.mean(); b_u = np.zeros(nu); b_i = np.zeros(ni)
for it in range(10):
    b_u = np.bincount(rows, ratings - mu - b_i[cols], nu) / (np.bincount(rows, minlength=nu) + 5)
    b_i = np.bincount(cols, ratings - mu - b_u[rows], ni) / (np.bincount(cols, minlength=ni) + 5)
res = ratings - mu - b_u[rows] - b_i[cols]
P = r2.normal(0, 0.1, (nu, 10)); Q = r2.normal(0, 0.1, (ni, 10))
byu = [np.where(rows == u)[0] for u in range(nu)]; byi = [np.where(cols == i)[0] for i in range(ni)]
for it in range(15):
    for u in range(nu): j = byu[u]; A = Q[cols[j]]; P[u] = np.linalg.solve(A.T @ A + 5 * np.eye(10), A.T @ res[j])
    for i in range(ni):
        j = byi[i]
        if len(j): A = P[rows[j]]; Q[i] = np.linalg.solve(A.T @ A + 5 * np.eye(10), A.T @ res[j])
from sklearn.decomposition import PCA
Z = PCA(2).fit_transform(Q[cnt >= 30])
main = np.argmax(G * (1 + 0.01 * np.arange(6)), 1)[cnt >= 30]
only = G[cnt >= 30].sum(1) == 1
fig, ax = plt.subplots(figsize=(7.5, 5))
cols6 = [ORANGE, GOLD, BLUE, PURPLE, PINK, TEAL]
for g in range(6):
    sel = only & (main == g); ax.scatter(*Z[sel].T, s=26, color=cols6[g], label=genres[g])
ax.scatter(*Z[~only].T, s=10, color=GREY, alpha=0.5, label="several genres")
ax.legend(fontsize=9.5, ncol=2); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Movies placed by their learned factors\n(genres were never shown to the model)", fontsize=11)
save(fig, "l20-map")
print("movies shown", (cnt >= 30).sum(), "single-genre", only.sum())

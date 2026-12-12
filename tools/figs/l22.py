import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import *
# agent-environment loop
fig, ax = plt.subplots(figsize=(8.5, 3.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
for x, label, c in ((1.2, "Agent\n(policy π)", BLUE), (6.6, "Environment\n(the grid world)", TEAL)):
    ax.add_patch(FancyBboxPatch((x, 1.2), 2.2, 1.6, boxstyle="round,pad=0.1", fc=c, ec="none", alpha=0.85))
    ax.text(x + 1.1, 2.0, label, ha="center", va="center", fontsize=12, color="white", weight="bold")
ax.add_patch(FancyArrowPatch((3.5, 2.6), (6.5, 2.6), arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.8))
ax.text(5.0, 2.85, "action  $a_t$", ha="center", fontsize=11)
ax.add_patch(FancyArrowPatch((6.5, 1.4), (3.5, 1.4), arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.8))
ax.text(5.0, 0.85, "next state  $s_{t+1}$,  reward  $r_{t+1}$", ha="center", fontsize=11)
ax.text(5.0, 3.7, "Goal: choose actions that maximise the total (discounted) reward", ha="center", fontsize=11)
save(fig, "l22-loop")

H, Wd = 4, 7; START, GOAL = (2, 0), (3, 6); CLIFF = {(3, c) for c in range(1, 6)}
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
states = [(r, c) for r in range(H) for c in range(Wd)]; idx = {s: i for i, s in enumerate(states)}
def terminal(s): return s == GOAL or s in CLIFF
def move(s, a):
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    return (r, c) if 0 <= r < H and 0 <= c < Wd else s
def reward(s2): return 10.0 if s2 == GOAL else (-10.0 if s2 in CLIFF else -0.1)
def vi(slip, gamma=0.99):
    V = np.zeros(len(states))
    while True:
        Q = np.zeros((len(states), 4))
        for s in states:
            if terminal(s): continue
            for a in range(4):
                outs = [(1 - 2 * slip, move(s, a)), (slip, move(s, (a + 1) % 4)), (slip, move(s, (a + 3) % 4))]
                Q[idx[s], a] = sum(p * (reward(s2) + gamma * (0 if terminal(s2) else V[idx[s2]])) for p, s2 in outs)
        Vn = Q.max(1)
        if np.abs(Vn - V).max() < 1e-8: return Vn, Q
        V = Vn
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, slip, title in ((axs[0], 0.0, "Moves go exactly where intended"), (axs[1], 0.1, "Moves slip sideways 20% of the time")):
    V, Q = vi(slip); img = V.reshape(H, Wd).copy()
    for s in CLIFF: img[s] = np.nan
    img[GOAL] = np.nan
    ax.imshow(img, cmap="Blues", vmin=-6, vmax=16)
    for s in states:
        if s in CLIFF: ax.add_patch(plt.Rectangle((s[1] - 0.5, s[0] - 0.5), 1, 1, color=PINK, alpha=0.8)); continue
        if s == GOAL: ax.add_patch(plt.Rectangle((s[1] - 0.5, s[0] - 0.5), 1, 1, color=GOLD)); ax.text(s[1], s[0], "goal", ha="center", va="center", fontsize=10); continue
        if s == (3, 0): continue
        a = int(np.argmax(Q[idx[s]])); dy, dx = MOVES[a]
        ax.annotate("", (s[1] + 0.3 * dx, s[0] + 0.3 * dy), (s[1] - 0.3 * dx, s[0] - 0.3 * dy), arrowprops=dict(arrowstyle="-|>", color=ORANGE if s == START else INK, lw=1.8))
    ax.text(3, 3, "cliff", ha="center", va="center", color="white", fontsize=11, weight="bold")
    ax.set_title(f"{title}\nvalue of the start (orange): {V[idx[START]]:.2f}", fontsize=11); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
save(fig, "l22-values")

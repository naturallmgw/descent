import numpy as np, matplotlib.pyplot as plt
from style import *

# 1,000 people: 1% sick, test catches 90%, false alarm 9%
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.set_xlim(0, 50); ax.set_ylim(-1.5, 21); ax.axis("off"); ax.grid(False)
idx = 0
cols = []
cols += [TEAL] * 9 + [GOLD] * 1 + [PINK] * 89 + [GREY] * 901
for i, c in enumerate(cols):
    r, k = divmod(i, 50)
    ax.add_patch(plt.Circle((k + 0.5, 19.5 - r), 0.38, color=c, alpha=0.95 if c != GREY else 0.35, lw=0))
items = [(TEAL, "9 sick, test positive"), (GOLD, "1 sick, test missed it"), (PINK, "89 healthy, false alarm"), (GREY, "901 healthy, test negative")]
for j, (c, lab) in enumerate(items):
    ax.add_patch(plt.Circle((1 + j * 12.5, -0.8), 0.45, color=c, alpha=0.95 if c != GREY else 0.4, lw=0))
    ax.text(1.8 + j * 12.5, -0.8, lab, va="center", fontsize=10.5)
save(fig, "m7-bayes")

rng = np.random.default_rng(7)
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, c in zip(range(4), (BLUE, ORANGE, PURPLE, TEAL)):
    rolls = rng.integers(1, 7, 2000)
    ax.plot(np.arange(1, 2001), np.cumsum(rolls) / np.arange(1, 2001), color=c, lw=1.3)
ax.axhline(3.5, color=PINK, ls="--", lw=1.5); ax.text(1500, 3.62, "expected value 3.5", color=PINK, fontsize=10.5)
ax.set_xscale("log"); ax.set_xlabel("number of rolls (log scale)"); ax.set_ylabel("average so far"); ax.set_ylim(1, 6)
ax.set_title("Four people each roll a die 2,000 times", fontsize=11)
save(fig, "m7-lln")

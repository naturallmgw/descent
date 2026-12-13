from style import *
# Lesson D16 figure: the forward (noising) and reverse (denoising) chains on 2D data,
# and how much signal and noise are left at each step.
import numpy as np
from matplotlib.patches import FancyArrowPatch

rng = np.random.default_rng(0)
K = 8; c = 2 * np.c_[np.cos(2 * np.pi * np.arange(K) / K), np.sin(2 * np.pi * np.arange(K) / K)]
x0 = c[rng.integers(K, size=1500)] + 0.1 * rng.normal(size=(1500, 2)); eps = rng.normal(size=x0.shape)
T = 200; beta = np.linspace(1e-4, 0.05, T); abar = np.cumprod(1 - beta)

fig = plt.figure(figsize=(13, 3.8))
ts = [0, 30, 70, 120, 200]
w, gap, left = 0.125, 0.03, 0.01
axs = [fig.add_axes([left + i * (w + gap), 0.25, w, w * 13 / 3.8]) for i in range(5)]
for a, t in zip(axs, ts):
    x = x0 if t == 0 else np.sqrt(abar[t - 1]) * x0 + np.sqrt(1 - abar[t - 1]) * eps
    a.scatter(*x.T, s=1.2, color=BLUE if t == 0 else (ORANGE if t == 200 else PURPLE), alpha=0.5, lw=0)
    a.set_xlim(-3.4, 3.4); a.set_ylim(-3.4, 3.4); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    a.set_title("x_0: data" if t == 0 else ("x_T: pure noise" if t == 200 else f"x_{t}"), fontsize=9.5)
ov = fig.add_axes([0, 0, 0.8, 1]); ov.set_xlim(0, 0.8); ov.set_ylim(0, 1); ov.axis("off")
for i in range(4):
    x1 = left + i * (w + gap) + w * 0.55; x2 = left + (i + 1) * (w + gap) + w * 0.45
    ov.add_patch(FancyArrowPatch((x1, 0.81), (x2, 0.81), arrowstyle="->", mutation_scale=11, color=GREY, lw=1.2, connectionstyle="arc3,rad=-0.25"))
    ov.add_patch(FancyArrowPatch((x2, 0.19), (x1, 0.19), arrowstyle="->", mutation_scale=11, color=TEAL, lw=1.4, connectionstyle="arc3,rad=-0.25"))
ov.text(0.39, 0.93, "forward q: add a little Gaussian noise at every step (fixed, nothing to learn)", ha="center", fontsize=9.5, color=GREY)
ov.text(0.39, 0.03, "reverse p_θ: a network predicts the noise, and we remove it step by step (this is what is learned)", ha="center", fontsize=9.5, color=TEAL)

a = fig.add_axes([0.84, 0.27, 0.15, 0.52])
t = np.arange(1, T + 1)
a.plot(t, np.sqrt(abar), color=BLUE, lw=1.8, label="signal √ᾱ_t")
a.plot(t, np.sqrt(1 - abar), color=ORANGE, lw=1.8, label="noise √(1 − ᾱ_t)")
a.set_xlabel("step t", fontsize=9); a.set_xlim(0, T); a.set_ylim(0, 1.05); a.text(6, 0.86, "signal √ᾱ_t", color=BLUE, fontsize=8.5); a.text(112, 0.82, "noise √(1−ᾱ_t)", color=ORANGE, fontsize=8.5)
a.set_title("x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε", fontsize=9)
for s in ("top", "right"): a.spines[s].set_visible(False)
save(fig, "d16-diffusion")

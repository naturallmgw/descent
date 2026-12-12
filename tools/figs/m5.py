import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import *

fig, ax = plt.subplots(figsize=(12, 4.6))
ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off"); ax.grid(False)
nodes = {"x": (1, 4.0, "x = 2"), "y": (1, 2.2, "y = −3"), "z": (1, 0.6, "z = 4"),
         "q": (4.6, 3.1, "q = x·y\n= −6"), "s": (7.6, 1.9, "s = q + z\n= −2"), "f": (10.6, 1.9, "f = s²\n= 4")}
grads = {"x": "∂f/∂x = 12", "y": "∂f/∂y = −8", "z": "∂f/∂z = −4", "q": "∂f/∂q = −4", "s": "∂f/∂s = −4", "f": "∂f/∂f = 1"}
for k, (x, y, lab) in nodes.items():
    w = 1.3 if k in "xyz" else 1.6
    ax.add_patch(FancyBboxPatch((x - w/2, y - 0.42), w, 0.84, boxstyle="round,pad=0.05", fc=BLUE, alpha=0.12, ec=BLUE, lw=1.4))
    ax.text(x, y, lab, ha="center", va="center", fontsize=11.5, color=INK)
    ax.text(x, y - 0.68, grads[k], ha="center", va="top", fontsize=10.5, color=ORANGE)
edges = [("x", "q", "local ∂q/∂x = y = −3"), ("y", "q", "local ∂q/∂y = x = 2"), ("q", "s", "local 1"), ("z", "s", "local 1"), ("s", "f", "local 2s = −4")]
for a, b, lab in edges:
    (x1, y1, _), (x2, y2, _) = nodes[a], nodes[b]
    ax.add_patch(FancyArrowPatch((x1 + 0.75, y1), (x2 - 0.85, y2), arrowstyle="-|>", mutation_scale=14, color=GREY, lw=1.5))
    ax.text((x1 + x2) / 2 + 0.05, (y1 + y2) / 2 + 0.3, lab, ha="center", fontsize=9, color=PURPLE)
ax.text(0.2, 4.85, "Forward pass: values flow right (blue).   Backward pass: gradients flow left (orange), each one = gradient arriving × local derivative.", fontsize=10.5, color=INK)
save(fig, "m5-graph")

# forward vs reverse mode cost
fig, ax = plt.subplots(figsize=(7, 3.6))
n = np.array([1, 10, 100, 1000, 10000])
ax.loglog(n, n, marker="o", color=BLUE, lw=2, label="forward mode: one pass per input")
ax.loglog(n, np.ones_like(n), marker="o", color=ORANGE, lw=2, label="reverse mode: one pass per output")
ax.set_xlabel("number of parameters (inputs)"); ax.set_ylabel("passes to get the full gradient")
ax.set_title("A loss has one output and many inputs", fontsize=11)
ax.legend(fontsize=9.5, frameon=False, loc="upper left")
save(fig, "m5-modes")

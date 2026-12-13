from style import *
# Lesson D20 figure: one graph with values flowing forward and gradients flowing back;
# why gradients add when a value is used twice; forward mode against reverse mode.
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw={"width_ratios": [1.6, 1.15, 0.95]})
for a in axes: a.set_xlim(0, 10); a.set_ylim(0, 10); a.axis("off")

def box(a, x, y, title, val, grad, leaf=False, w=1.35, h=1.45):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                               facecolor=GREY if leaf else "none", alpha=0.35 if leaf else 1, edgecolor=INK, lw=0.9))
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                               facecolor="none", edgecolor=INK, lw=0.9))
    a.text(x, y + 0.38, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)
    if val is not None: a.text(x, y - 0.05, val, ha="center", va="center", fontsize=8.5, color=BLUE)
    if grad is not None: a.text(x, y - 0.43, grad, ha="center", va="center", fontsize=8.5, color=ORANGE)

def arrow(a, p, q, col=INK, rad=0.0, lw=1.0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=col, lw=lw,
                                connectionstyle=f"arc3,rad={rad}"))

# Panel 1: L = (w·x + b − y)², values forward, gradients back
a = axes[0]
pos = {"w": (0.8, 8.0), "x": (0.8, 5.8), "b": (0.8, 3.6), "y": (0.8, 1.4),
       "z": (3.1, 7.0), "p": (5.1, 5.3), "r": (7.0, 3.4), "L": (9.0, 3.4)}
info = {"w": ("w", "2", "12", True), "x": ("x", "3", "8", True), "b": ("b", "1", "4", True),
        "y": ("y", "5", "−4", True), "z": ("z = w·x", "6", "4", False),
        "p": ("p = z + b", "7", "4", False), "r": ("r = p − y", "2", "4", False),
        "L": ("L = r²", "4", "1", False)}
for k, (t, v, g, leaf) in info.items():
    box(a, *pos[k], t, v, g, leaf, w=1.75 if not leaf else 1.2)
edges = [("w", "z"), ("x", "z"), ("z", "p"), ("b", "p"), ("p", "r"), ("y", "r"), ("r", "L")]
for s, d in edges:
    (x1, y1), (x2, y2) = pos[s], pos[d]
    arrow(a, (x1 + (0.65 if s in "wxby" else 0.92), y1), (x2 - 0.95, y2 + (0.25 if y1 > y2 else -0.25 if y1 < y2 else 0)), col=GREY)
a.text(3.0, 9.55, "blue: value (forward pass)", fontsize=9, color=BLUE, ha="left")
a.text(3.0, 8.95, "orange: gradient ∂L/∂node (backward pass)", fontsize=9, color=ORANGE, ha="left")
a.text(6.9, 1.3, "gradients flow back:\neach node multiplies the gradient\nfrom above by its local derivative",
       fontsize=8.5, color=ORANGE, ha="center")
a.text(4.6, 0.2, "∂L/∂w = ∂L/∂z · x = 4 · 3 = 12", fontsize=9, color=INK, ha="center")
a.set_title("one graph, two passes:  L = (w·x + b − y)²", fontsize=10)

# Panel 2: a value used twice; the gradients from both paths add
a = axes[1]
box(a, 1.4, 5.0, "a", "3", "2 + 6 = 8", True, w=2.1)
box(a, 5.0, 7.4, "u = 2a", "6", "1", w=2.0)
box(a, 5.0, 2.6, "v = a²", "9", "1", w=2.0)
box(a, 8.6, 5.0, "f = u + v", "15", "1", w=2.3)
arrow(a, (2.5, 5.5), (3.95, 7.2), col=GREY); arrow(a, (2.5, 4.5), (3.95, 2.8), col=GREY)
arrow(a, (6.05, 7.2), (7.4, 5.5), col=GREY); arrow(a, (6.05, 2.8), (7.4, 4.5), col=GREY)
a.text(2.6, 6.9, "1 · 2 = 2", fontsize=8.5, color=ORANGE, ha="right")
a.text(2.6, 2.9, "1 · 2a = 6", fontsize=8.5, color=ORANGE, ha="right")
a.text(5.0, 9.4, "f = 2a + a²,   df/da = 2 + 2a = 8", ha="center", fontsize=9, color=INK)
a.text(5.0, 0.4, "one contribution per path, so\nbackward uses grad += , never grad =", ha="center", fontsize=8.5, color=ORANGE)
a.set_title("a value used twice", fontsize=10)

# Panel 3: forward mode versus reverse mode for n inputs and one output
a = axes[2]
ys = [8.4, 6.8, 5.2, 3.6]
for i, yy in enumerate(ys):
    a.add_patch(FancyBboxPatch((0.6, yy - 0.4), 1.2, 0.8, boxstyle="round,pad=0.03", facecolor="none", edgecolor=INK, lw=0.8))
    a.text(1.2, yy, f"w{i + 1}", ha="center", va="center", fontsize=9, color=INK)
    arrow(a, (1.9, yy), (6.6, 6.0), col=BLUE, lw=0.9)
    arrow(a, (6.6, 6.0 - 0.25), (1.95, yy - 0.25), col=ORANGE, lw=0.9, rad=0.08)
a.add_patch(FancyBboxPatch((6.7, 5.4), 1.4, 1.2, boxstyle="round,pad=0.03", facecolor="none", edgecolor=INK, lw=0.8))
a.text(7.4, 6.0, "loss", ha="center", va="center", fontsize=9, color=INK)
a.text(5.0, 2.2, "forward mode: one pass per input", ha="center", fontsize=8.5, color=BLUE)
a.text(5.0, 1.4, "reverse mode: one pass for all inputs", ha="center", fontsize=8.5, color=ORANGE)
a.text(5.0, 0.4, "a network: millions of weights, one loss", ha="center", fontsize=8.5, color=INK)
a.set_title("why training uses reverse mode", fontsize=10)
save(fig, "d20-autograd")

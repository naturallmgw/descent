from style import *
# Lesson D18 figure: the cart-pole; value-based learning (DQN) with its replay buffer and target network;
# policy-based learning (policy gradient, actor-critic).
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
for a in axes: a.set_xlim(0, 10); a.set_ylim(0, 10); a.axis("off")

# Panel 1: the cart-pole
a = axes[0]
a.plot([0.5, 9.5], [3, 3], color=GREY, lw=1.5)
a.add_patch(Rectangle((3.6, 3.05), 2.4, 1.1, facecolor=BLUE, edgecolor=INK, lw=0.8, zorder=3))
for cx in (4.1, 5.5): a.add_patch(Circle((cx, 3.05), 0.22, facecolor="white", edgecolor=INK, lw=0.8, zorder=4))
th = np.radians(14); px, py = 4.8, 4.15; L = 4.2
a.plot([px, px + L * np.sin(th)], [py, py + L * np.cos(th)], color=ORANGE, lw=5, solid_capstyle="round", zorder=4)
a.plot([px, px], [py, py + 3.2], color=GREY, lw=0.8, ls="--")
a.text(px + 0.12, py + 3.0, "θ", fontsize=12, color=INK)
for x0, x1, lab in ((3.4, 1.6, "push left"), (6.2, 8.0, "push right")):
    a.add_patch(FancyArrowPatch((x0, 3.6), (x1, 3.6), arrowstyle="-|>", mutation_scale=14, color=PURPLE, lw=2))
    a.text((x0 + x1) / 2, 2.2, lab, ha="center", fontsize=9, color=PURPLE)
a.text(5, 1.0, "state: cart position and speed, pole angle θ and its turning speed\n"
               "+1 reward for every step the pole stays up", ha="center", fontsize=8.5, color=INK)
a.set_title("the task: keep the pole up\nby pushing the cart", fontsize=10)

def box(a, x, y, w, h, text, colour, fs=9):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=colour, edgecolor=INK, lw=0.8, alpha=0.9))
    a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)
def arrow(a, p, q, colour=INK):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=colour, lw=1.4))

# Panel 2: value-based, DQN
a = axes[1]
box(a, 0.3, 6.9, 2.6, 1.4, "state s", "white")
box(a, 3.7, 6.7, 2.7, 1.8, "Q-network", BLUE)
box(a, 7.2, 6.9, 2.6, 1.4, "Q(s, left)\nQ(s, right)", "white", 8.5)
arrow(a, (2.95, 7.6), (3.65, 7.6)); arrow(a, (6.45, 7.6), (7.15, 7.6))
box(a, 0.3, 3.6, 3.6, 1.6, "replay buffer\n(s, a, r, s')", GOLD, 8.5)
box(a, 5.6, 3.6, 4.1, 1.6, "frozen target\nnetwork", TEAL, 8.5)
arrow(a, (2.1, 5.3), (4.2, 6.6)); arrow(a, (7.6, 5.3), (5.6, 6.6))
a.text(5.0, 2.4, "target  y = r + γ · max Q_target(s', a')\npick the action with the largest Q",
       ha="center", fontsize=8.5, color=INK)
a.set_title("value-based: learn how good each\naction is (DQN)", fontsize=10)

# Panel 3: policy-based
a = axes[2]
box(a, 0.3, 6.9, 2.6, 1.4, "state s", "white")
box(a, 3.7, 6.7, 2.7, 1.8, "policy\nnetwork", ORANGE)
box(a, 7.2, 6.9, 2.6, 1.4, "π(left | s)\nπ(right | s)", "white", 8.5)
arrow(a, (2.95, 7.6), (3.65, 7.6)); arrow(a, (6.45, 7.6), (7.15, 7.6))
box(a, 3.2, 3.6, 3.7, 1.6, "critic: value V(s)", PINK, 8.5)
arrow(a, (5.05, 5.3), (5.05, 6.6))
a.text(5.0, 2.4, "sample actions; make the ones that did\nbetter than the critic expected more likely",
       ha="center", fontsize=8.5, color=INK)
a.set_title("policy-based: learn what to do\n(REINFORCE, actor-critic, PPO)", fontsize=10)
save(fig, "d18-rl")

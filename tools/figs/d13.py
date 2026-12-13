from style import *
# Lesson D13 figure: how a chat model is made (pretraining, instruction tuning, preference tuning); a LoRA layer.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
for a in (a1, a2): a.set_aspect("equal"); a.axis("off")
def box(a, x, y, w, h, col, text, fs=10, alpha=0.3):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03,rounding_size=0.1", facecolor=col, alpha=alpha, edgecolor=col, lw=1.4))
    a.text(x, y, text, ha="center", va="center", fontsize=fs)
def arr(a, p, q, col=INK, lw=1.3):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=11, color=col, lw=lw))

# (a) the three stages
a1.text(3.75, 5.3, "From text predictor to assistant", ha="center", fontsize=11, fontweight="bold")
stages = [(4.2, BLUE, "1. Pretraining", "predict the next token of\ntrillions of tokens of text", "base model:\ncontinues any text"),
          (2.5, TEAL, "2. Instruction tuning", "next-token loss on tens of thousands\nof written (prompt, answer) pairs", "follows instructions"),
          (0.8, PURPLE, "3. Preference tuning", "RLHF or DPO on pairs of answers\nwhere people chose the better one", "helpful, honest,\nharmless answers")]
for y, col, name, what, result in stages:
    box(a1, 0.9, y, 2.4, 1.0, col, name, fs=10, alpha=0.4)
    a1.text(2.35, y, what, ha="left", va="center", fontsize=9)
    box(a1, 6.9, y, 2.1, 0.9, GREY, result, fs=9)
    arr(a1, (5.45, y), (5.8, y))
for y0, y1 in [(3.7, 3.0), (2.0, 1.3)]: arr(a1, (0.9, y0), (0.9, y1))
a1.text(3.75, -0.25, "stage 1 takes almost all the compute; stages 2 and 3 are short fine-tuning runs", ha="center", fontsize=9, color=GREY)
a1.set_xlim(-0.6, 8.1); a1.set_ylim(-0.7, 5.7)

# (b) LoRA
a2.text(2.6, 5.3, "LoRA: freeze W, learn a thin update", ha="center", fontsize=11, fontweight="bold")
box(a2, 2.6, -0.1, 2.4, 0.45, GREY, "input x  (d_in numbers)", fs=9.5)
a2.add_patch(plt.Rectangle((0.0, 1.0), 2.2, 2.2, facecolor=BLUE, alpha=0.3, edgecolor=BLUE, lw=1.4))
a2.text(1.1, 2.25, "W", ha="center", va="center", fontsize=16); a2.text(1.1, 1.55, "d_in × d_out\nfrozen", ha="center", va="center", fontsize=9)
a2.add_patch(plt.Rectangle((3.0, 1.0), 0.45, 2.2, facecolor=ORANGE, alpha=0.4, edgecolor=ORANGE, lw=1.4))
a2.text(3.22, 2.1, "A", ha="center", va="center", fontsize=13); a2.text(3.22, 3.35, "d_in × r", ha="center", fontsize=8.5)
a2.add_patch(plt.Rectangle((4.0, 2.75), 2.2, 0.45, facecolor=ORANGE, alpha=0.4, edgecolor=ORANGE, lw=1.4))
a2.text(5.1, 2.97, "B", ha="center", va="center", fontsize=13); a2.text(5.1, 2.45, "r × d_out, starts at 0", ha="center", fontsize=8.5)
a2.text(5.1, 1.7, "both trained", ha="center", fontsize=9.5, color=ORANGE)
arr(a2, (2.1, 0.15), (1.1, 0.95)); arr(a2, (3.1, 0.15), (3.22, 0.95))
arr(a2, (3.47, 2.97), (3.98, 2.97), col=ORANGE)
a2.add_patch(plt.Circle((2.6, 4.1), 0.17, facecolor="none", edgecolor=INK, lw=1.4)); a2.text(2.6, 4.1, "+", ha="center", va="center", fontsize=12)
arr(a2, (1.1, 3.25), (2.45, 4.0)); arr(a2, (5.6, 3.25), (2.78, 4.05), col=ORANGE)
a2.text(2.6, 4.6, "y = xW + (α/r) xAB", ha="center", fontsize=10.5)
a2.text(2.6, -0.75, "r = 8 on a 4096 × 4096 matrix: 65,536 trained numbers instead of 16.8 million", ha="center", fontsize=8.5, color=GREY)
a2.set_xlim(-0.6, 6.6); a2.set_ylim(-1.1, 5.7)
fig.tight_layout(); save(fig, "d13-llm")

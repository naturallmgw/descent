from style import *
# Lesson D10 figure: an RNN unrolled through time, and the inside of an LSTM cell.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw=dict(width_ratios=[1.25, 1]))
for a in (a1, a2): a.set_aspect("equal"); a.axis("off")
def box(a, x, y, w, h, col, text, fs=10):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor=col, alpha=0.3, edgecolor=col, lw=1.6))
    a.text(x, y, text, ha="center", va="center", fontsize=fs)
def arr(a, p, q, col=INK, lw=1.4, ls="-", rad=0.0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=11, color=col, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"))

# (a) unrolled RNN
letters_in, letters_out = [".", "a", "n", "n"], ["a", "n", "n", "a"]
for t in range(4):
    x = 1.0 + 2.2 * t
    box(a1, x, 0, 1.3, 0.8, BLUE, f"h{t + 1}")
    a1.text(x, -1.9, f"“{letters_in[t]}”", ha="center", va="center", fontsize=11); arr(a1, (x, -1.6), (x, -0.45))
    a1.text(x, 1.9, f"“{letters_out[t]}”?", ha="center", va="center", fontsize=11); arr(a1, (x, 0.45), (x, 1.6))
    if t < 3: arr(a1, (x + 0.7, 0), (x + 1.5, 0), col=ORANGE, lw=2); a1.text(x + 1.1, 0.22, "Wh", color=ORANGE, fontsize=9, ha="center")
arr(a1, (-1.0, 0), (0.3, 0), col=ORANGE, lw=2); a1.text(-1.1, 0.35, "h0 = 0", fontsize=9, ha="left")
a1.text(4.3, -2.75, "input  x_t  (weights Wx, the same at every step)", ha="center", fontsize=9.5)
a1.text(4.3, 2.65, "prediction of the next letter  (Wy)", ha="center", fontsize=9.5)
a1.text(4.3, 3.35, "An RNN unrolled through time", ha="center", fontsize=11, fontweight="bold")
a1.text(4.3, -3.45, "backpropagation through time runs the orange arrows in reverse,\nmultiplying by Wh and tanh′ at every step", ha="center", fontsize=9, va="center")
a1.set_xlim(-1.3, 9.0); a1.set_ylim(-4.0, 3.7)

# (b) LSTM cell
a2.plot([-0.4, 6.4], [2.2, 2.2], color=TEAL, lw=3.5); a2.add_patch(FancyArrowPatch((6.0, 2.2), (6.6, 2.2), arrowstyle="->", mutation_scale=16, color=TEAL, lw=3.5))
a2.text(-0.4, 2.55, "c(t−1)", fontsize=10, color=TEAL); a2.text(6.0, 2.55, "c(t)", fontsize=10, color=TEAL)
a2.text(3.0, 2.95, "cell state: a conveyor belt", ha="center", fontsize=9.5, color=TEAL)
for cx, sym in [(1.5, "×"), (3.4, "+")]:
    a2.add_patch(Circle((cx, 2.2), 0.28, facecolor="none", edgecolor=INK, lw=1.4)); a2.text(cx, 2.2, sym, ha="center", va="center", fontsize=12)
box(a2, 1.5, 0.3, 0.9, 0.7, PINK, "f"); arr(a2, (1.5, 0.65), (1.5, 1.92))
box(a2, 2.9, 0.3, 0.9, 0.7, GOLD, "i"); box(a2, 3.9, 0.3, 0.9, 0.7, PURPLE, "u")
a2.add_patch(Circle((3.4, 1.2), 0.24, facecolor="none", edgecolor=INK, lw=1.2)); a2.text(3.4, 1.2, "×", ha="center", va="center", fontsize=11)
arr(a2, (2.9, 0.65), (3.25, 1.05)); arr(a2, (3.9, 0.65), (3.55, 1.05)); arr(a2, (3.4, 1.44), (3.4, 1.92))
box(a2, 5.2, 0.3, 0.9, 0.7, ORANGE, "o")
a2.add_patch(Circle((5.2, 1.2), 0.24, facecolor="none", edgecolor=INK, lw=1.2)); a2.text(5.2, 1.2, "×", ha="center", va="center", fontsize=11)
arr(a2, (5.2, 0.65), (5.2, 0.96)); arr(a2, (5.0, 2.2), (5.2, 1.44), rad=0.3); a2.text(4.75, 1.75, "tanh", fontsize=8.5)
arr(a2, (5.44, 1.2), (6.5, 1.2)); a2.text(6.1, 0.9, "h(t)", fontsize=10)
a2.plot([0.2, 5.2], [-0.7, -0.7], color=GRID, lw=1.2)
for xx in [1.5, 2.9, 3.9, 5.2]: arr(a2, (xx, -0.7), (xx, -0.05))
a2.text(2.7, -1.15, "each gate reads h(t−1) and the input x(t)", ha="center", fontsize=9.5)
a2.text(3.0, -1.95, "f forgets, i and u write, o reads out;\nf, i, o are sigmoids between 0 and 1", ha="center", fontsize=9, va="center")
a2.text(3.0, 3.6, "Inside an LSTM cell", ha="center", fontsize=11, fontweight="bold")
a2.set_xlim(-0.6, 6.9); a2.set_ylim(-2.6, 3.9)
fig.tight_layout(); save(fig, "d10-rnn")
